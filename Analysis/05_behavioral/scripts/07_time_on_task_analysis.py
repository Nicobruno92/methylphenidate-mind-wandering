#!/usr/bin/env python3
"""
07 - Time-on-Task Analysis
==========================

Analyzes the effect of time-on-task on mental state reports.

Preregistered Hypothesis H1a: Reduced Time-on-Task Effect
    Tests if methylphenidate reduces the time-on-task effect, leading to
    less pronounced increase in off-task reports during SART 2 vs SART 1.

Two approaches:
    - Categorical: mental_state ~ treatment × sart_order (SART 1 vs 2)
    - Continuous: mental_state ~ treatment × time_on_task (trial counter)

Statistical companion: 07_time_on_task_analysis.R (multinomial GEE with LRT)

Outputs:
    - Raincloud plots: Mental states by sart_order and treatment
    - Line plots: Time-on-task effect by treatment
    - Forest plots: Treatment × time-on-task interaction effects
    - CSV: Descriptive statistics, proportions by sart_order
"""

import os
import sys
from pathlib import Path
from typing import List, Optional, Dict

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils import (
    TIME_ON_TASK_OUTPUT_DIR, TIME_ON_TASK_FIGURES_DIR, TIME_ON_TASK_STATS_DIR, TIME_ON_TASK_REPORT,
    PROBE_RESPONSE_ORDER, KEY_MENTAL_STATES,
    MIN_PROBE_RESPONSES, TREATMENT_PALETTE, COLORS,
    load_unified_trial_data, load_unified_probe_data,
    create_raincloud_plot, save_figure,
    create_stepped_forest_plot,
    normalize_gee_results, normalize_gee_model_comparison,
    generate_subjective_probe_report,
    filter_participants,
)
from utils.plotting import (
    create_combined_winning_gee_plot, ABOUT_TASK_COLOR, MENTAL_STATE_ABBREV,
    create_combined_time_on_task_plot, create_combined_block_x_time_gee_plot,
    compute_time_on_task_bins,
)


# =============================================================================
# CONFIGURATION
# =============================================================================

OUTPUT_DIR = TIME_ON_TASK_OUTPUT_DIR
FIGURES_DIR = TIME_ON_TASK_FIGURES_DIR
STATS_DIR = TIME_ON_TASK_STATS_DIR
REPORT_PATH = TIME_ON_TASK_REPORT

ANALYSIS_NAME = "Time-on-Task Analysis (H1a)"
TREATMENT_VAR = "treatment"  # Actual drug received

# Treatement order palette
SART_ORDER_PALETTE = ["#9AC529", "#F38A31"]  # Green for SART1, Orange for SART2

# Probe state palette — built from config.yaml NPG colors (same logic as plotting.py)
_npg_colors = list(COLORS.values())
PROBE_STATE_PALETTE = {
    s: _npg_colors[i % len(_npg_colors)]
    for i, s in enumerate(PROBE_RESPONSE_ORDER)
}
if "about-task" in PROBE_STATE_PALETTE:
    PROBE_STATE_PALETTE["about-task"] = ABOUT_TASK_COLOR  # avoid collision with MPH turquoise

# Formula strings for stepped forest plot panel titles
FORMULA_STRINGS_SART = {
    "M0_treatment":   "P(state) ~ treatment",
    "M1_additive":    "P(state) ~ treatment + sart_order",
    "M2_interaction": "P(state) ~ treatment × sart_order",
}

FORMULA_STRINGS_TOT = {
    "M0_treatment":   "P(state) ~ treatment",
    "M1_additive":    "P(state) ~ treatment + time_on_task_z",
    "M2_interaction": "P(state) ~ treatment × time_on_task_z",
}

FORMULA_STRINGS_TOS = {
    "M0_treatment":   "P(state) ~ treatment",
    "M1_additive":    "P(state) ~ treatment + time_on_sart_z",
    "M2_interaction": "P(state) ~ treatment × time_on_sart_z",
}

# Analysis D: block × SART time.
# M2 = all 2-way interactions (treatment × time restores the H1a slope-modulation
# test). The full 3-way treatment × sart_order × time is excluded — non-identifiable
# for nomLORgee (robust covariance non-positive-definite).
FORMULA_STRINGS_BXT = {
    "M0_treatment":   "P(state) ~ treatment",
    "M1_additive":    "P(state) ~ treatment + sart_order × time_on_sart_z",
    "M2_interaction": "P(state) ~ (treatment + sart_order + time_on_sart_z)²  [2-way; 3-way excluded]",
}


# =============================================================================
# DATA LOADING
# =============================================================================

def load_data(data_type: str = "probe") -> pd.DataFrame:
    """Load unified data (probe or trial level)."""
    if data_type == "probe":
        print("Loading preprocessed unified probe data...")
        from utils import load_unified_probe_data
        df = load_unified_probe_data()
    else:
        print("Loading preprocessed unified trial data...")
        from utils import load_unified_trial_data
        df = load_unified_trial_data()
    
    print(f"  Loaded {len(df)} observations, {df['ID'].nunique()} participants")
    return df


# =============================================================================
# ANALYSIS FUNCTIONS
# =============================================================================

def compute_proportions_by_sart_order(df: pd.DataFrame) -> pd.DataFrame:
    """Compute mental state proportions per subject, treatment, and sart_order."""
    counts = (
        df.groupby(["ID", TREATMENT_VAR, "sart_order", "probe_response"])
        .size()
        .reset_index(name="count")
    )
    
    totals = (
        counts.groupby(["ID", TREATMENT_VAR, "sart_order"])["count"]
        .sum()
        .reset_index(name="total")
    )
    
    props = counts.merge(totals, on=["ID", TREATMENT_VAR, "sart_order"])
    props["proportion"] = props["count"] / props["total"]
    
    return props


def compute_sart_order_effect(props: pd.DataFrame) -> pd.DataFrame:
    """Compute within-subject SART order effect (SART2 - SART1)."""
    pivot = props.pivot_table(
        index=["ID", TREATMENT_VAR, "probe_response"],
        columns="sart_order",
        values="proportion",
        fill_value=0
    ).reset_index()
    
    if 1 in pivot.columns and 2 in pivot.columns:
        pivot["sart_order_effect"] = pivot[2] - pivot[1]
    
    return pivot


# =============================================================================
# VISUALIZATION
# =============================================================================

def create_sart_order_raincloud_grid(
    props: pd.DataFrame,
    mental_states: List[str],
    ncols: int = 3
) -> plt.Figure:
    """Create grid of raincloud plots showing sart_order effect per mental state."""
    import ptitprince as pt
    
    nrows = int(np.ceil(len(mental_states) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows))
    axes = axes.flatten() if len(mental_states) > 1 else [axes]
    
    for i, state in enumerate(mental_states):
        if i >= len(axes):
            break
        ax = axes[i]
        state_data = props[props["probe_response"] == state].copy()
        
        if len(state_data) > 0:
            # Convert sart_order to string for plotting
            state_data["sart_order_str"] = "SART " + state_data["sart_order"].astype(int).astype(str)
            
            pt.RainCloud(
                x="sart_order_str",
                y="proportion",
                data=state_data,
                ax=ax,
                palette=SART_ORDER_PALETTE,
                bw=0.2,
                width_viol=0.6,
                alpha=0.65,
                dodge=False,
                pointplot=True,
                move=0.2
            )
        ax.set_title(state.upper(), fontsize=11, fontweight='bold')
        ax.set_xlabel('')
        ax.set_ylabel('Proportion')
    
    for i in range(len(mental_states), len(axes)):
        axes[i].set_visible(False)
    
    fig.suptitle('Mental State Proportions by SART Order', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout(pad=0.5)
    plt.subplots_adjust(left=0.05, right=0.98, top=0.98, bottom=0.05)
    return fig


def create_treatment_raincloud_grid(
    props: pd.DataFrame,
    mental_states: List[str],
    ncols: int = 3
) -> plt.Figure:
    """Create grid of raincloud plots showing treatment effect per mental state."""
    import ptitprince as pt
    
    nrows = int(np.ceil(len(mental_states) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows))
    axes = axes.flatten() if len(mental_states) > 1 else [axes]
    
    for i, state in enumerate(mental_states):
        if i >= len(axes):
            break
        ax = axes[i]
        state_data = props[props["probe_response"] == state].copy()
        
        if len(state_data) > 0:
            pt.RainCloud(
                x=TREATMENT_VAR,
                y="proportion",
                data=state_data,
                ax=ax,
                palette=TREATMENT_PALETTE,
                bw=0.2,
                width_viol=0.6,
                alpha=0.65,
                dodge=False,
                pointplot=True,
                move=0.2
            )
        ax.set_title(state.upper(), fontsize=11, fontweight='bold')
        ax.set_xlabel('')
        ax.set_ylabel('Proportion')
    
    for i in range(len(mental_states), len(axes)):
        axes[i].set_visible(False)
    
    fig.suptitle('Mental State Proportions by Treatment', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout(pad=0.5)
    plt.subplots_adjust(left=0.05, right=0.98, top=0.98, bottom=0.05)
    return fig


def create_interaction_raincloud_grid(
    props: pd.DataFrame,
    mental_states: List[str],
    ncols: int = 3
) -> plt.Figure:
    """Create grid showing treatment × sart_order interaction per mental state."""
    import ptitprince as pt
    
    nrows = int(np.ceil(len(mental_states) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows))
    axes = axes.flatten() if len(mental_states) > 1 else [axes]
    
    for i, state in enumerate(mental_states):
        if i >= len(axes):
            break
        ax = axes[i]
        state_data = props[props["probe_response"] == state].copy()
        
        if len(state_data) > 0:
            # Convert sart_order to string for hue
            state_data["sart_order_str"] = "SART " + state_data["sart_order"].astype(int).astype(str)
            
            pt.RainCloud(
                x=TREATMENT_VAR,
                y="proportion",
                hue="sart_order_str",
                data=state_data,
                ax=ax,
                palette=SART_ORDER_PALETTE,
                bw=0.2,
                width_viol=0.5,
                alpha=0.65,
                dodge=True,
                pointplot=True,
                move=0.2
            )
            ax.legend(title="", loc="upper right", fontsize=8)
        ax.set_title(state.upper(), fontsize=11, fontweight='bold')
        ax.set_xlabel('')
        ax.set_ylabel('Proportion')
    
    for i in range(len(mental_states), len(axes)):
        axes[i].set_visible(False)
    
    fig.suptitle('Treatment × SART Order Interaction', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout(pad=0.5)
    plt.subplots_adjust(left=0.05, right=0.98, top=0.98, bottom=0.05)
    return fig


def create_sart_order_effect_plot(effect_df: pd.DataFrame) -> plt.Figure:
    """Create violin plot showing SART order effect by treatment."""
    plot_df = effect_df[effect_df["probe_response"].isin(PROBE_RESPONSE_ORDER)].copy()
    plot_df["probe_response"] = pd.Categorical(
        plot_df["probe_response"], 
        categories=PROBE_RESPONSE_ORDER, 
        ordered=True
    )
    plot_df = plot_df.sort_values("probe_response")
    
    fig, ax = plt.subplots(figsize=(8, 4))
    
    sns.violinplot(
        data=plot_df, x="probe_response", y="sart_order_effect",
        hue=TREATMENT_VAR, hue_order=["Placebo", "Methylphenidate"],
        palette=TREATMENT_PALETTE, alpha=0.3, inner=None, ax=ax, split=True
    )
    
    ax.axhline(0, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
    ax.set_xlabel("Mental State", fontsize=12, fontweight='bold')
    ax.set_ylabel("SART Order Effect\n(SART 2 - SART 1)", fontsize=12, fontweight='bold')
    ax.set_title("Time-on-Task Effect by Treatment", fontsize=14, fontweight='bold')
    ax.legend(title="Treatment", loc="upper right")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout(pad=0.5)
    plt.subplots_adjust(left=0.05, right=0.98, top=0.98, bottom=0.05)
    
    return fig


def create_time_on_task_line_plot(df: pd.DataFrame, use_bands: bool = False) -> plt.Figure:
    """Create line plot showing proportion of off-task states over time."""
    # Get probe-level data with time bins
    probe_df = compute_time_on_task_bins(df, n_bins=8)
    
    # Compute off-task proportion (all non-on-task states)
    probe_df["is_off_task"] = probe_df["probe_response"] != "on-task"
    
    # Aggregate by time bin and treatment
    agg = (
        probe_df.groupby(["ID", TREATMENT_VAR, "time_bin"])["is_off_task"]
        .mean()
        .reset_index(name="off_task_proportion")
    )
    
    # Compute mean and SE
    summary = (
        agg.groupby([TREATMENT_VAR, "time_bin"])["off_task_proportion"]
        .agg(["mean", "sem"])
        .reset_index()
    )
    
    fig, ax = plt.subplots(figsize=(8, 5))
    
    for i, treatment in enumerate(["Placebo", "Methylphenidate"]):
        data = summary[summary[TREATMENT_VAR] == treatment]
        if len(data) > 0:
            x = range(len(data))
            y = data["mean"].values
            color = TREATMENT_PALETTE[i]
            if use_bands:
                y_upper = np.clip(y + 1.96 * data["sem"].values, 0, 1)
                y_lower = np.clip(y - 1.96 * data["sem"].values, 0, 1)
                ax.plot(x, y, color=color, linewidth=2.5, marker='o', markersize=8,
                        label=treatment, zorder=3)
                ax.fill_between(x, y_lower, y_upper, color=color, alpha=0.25, zorder=1)
            else:
                ax.errorbar(
                    x, y, yerr=data["sem"].values,
                    label=treatment, color=color,
                    marker='o', markersize=8, linewidth=2, capsize=4
                )
    
    ax.set_xlabel("Time on Task (Quartiles)", fontsize=12, fontweight='bold')
    ax.set_ylabel("Off-Task Proportion", fontsize=12, fontweight='bold')
    ax.set_title("Off-Task Reports Over Time by Treatment", fontsize=14, fontweight='bold')
    ax.legend(title="Treatment", loc="upper left")
    ax.set_xticks(range(len(summary["time_bin"].unique())))
    ax.set_xticklabels(sorted(summary["time_bin"].unique()))
    ax.grid(axis='y', alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(pad=0.5)
    plt.subplots_adjust(left=0.05, right=0.98, top=0.98, bottom=0.05)
    
    return fig


def create_sart_order_line_per_state(props: pd.DataFrame) -> plt.Figure:
    """
    Line plot of mental-state proportions by SART order × treatment.

    One panel per mental state. X-axis = first vs. second SART block.
    Lines represent MPH and Placebo. Shaded band = 95 % CI across subjects.
    Reveals whether MPH attenuates the vigilance-decrement effect.

    Parameters
    ----------
    props : pd.DataFrame
        Output of compute_proportions_by_sart_order():
        columns ID, treatment, sart_order, probe_response, proportion.

    Returns
    -------
    plt.Figure
    """
    fig, axes = plt.subplots(2, 3, figsize=(10, 5))
    axes_flat = axes.flatten()

    for i, state in enumerate(KEY_MENTAL_STATES):
        ax = axes_flat[i]
        sub = props[props["probe_response"] == state].copy()

        summary = (
            sub.groupby([TREATMENT_VAR, "sart_order"])["proportion"]
            .agg(["mean", "sem"])
            .reset_index()
        )
        for j, (trt, color) in enumerate(
            zip(["Placebo", "Methylphenidate"], TREATMENT_PALETTE)
        ):
            trt_data = summary[summary[TREATMENT_VAR] == trt].sort_values("sart_order")
            if trt_data.empty:
                continue
            x = trt_data["sart_order"].values
            y = trt_data["mean"].values
            se = trt_data["sem"].values
            ax.plot(x, y, marker="o", color=color, lw=2.2, ms=7, zorder=3,
                    label="Placebo" if trt == "Placebo" else "MPH")
            ax.fill_between(x, y - 1.96 * se, y + 1.96 * se,
                            color=color, alpha=0.15, zorder=1)

        state_labels = {
            "on-task": "On-task", "about-task": "About-task",
            "distracted": "Distracted", "deliberate": "Deliberate",
            "spontaneous": "Spontaneous", "blank": "Blank",
        }
        ax.set_title(state_labels.get(state, state), fontsize=11, fontweight="bold")
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["SART 1", "SART 2"], fontsize=10)
        ax.set_xlabel("SART block order", fontsize=10)
        ax.set_ylabel("Mean proportion ± 95% CI", fontsize=10)
        ax.set_xlim(0.7, 2.3)
        ax.spines[["top", "right"]].set_visible(False)

def create_time_on_task_state_line_plot(df: pd.DataFrame) -> plt.Figure:
    """
    Line plot showing all mental states by time_on_task bin.
    Differentiates mind state by hue and color, and treatment by alpha/linestyle.
    """
    probe_df = compute_time_on_task_bins(df, n_bins=8)
    
    # Aggregation per subject, treatment, time bin, and probe response
    agg = (
        probe_df.groupby(["ID", TREATMENT_VAR, "time_bin", "probe_response"])
        .size()
        .reset_index(name="count")
    )
    
    # Get totals per time bin/treatment to compute proportions
    totals = (
        agg.groupby(["ID", TREATMENT_VAR, "time_bin"])["count"]
        .sum()
        .reset_index(name="total")
    )
    
    agg = agg.merge(totals, on=["ID", TREATMENT_VAR, "time_bin"])
    agg["proportion"] = agg["count"] / agg["total"]
    
    # Final summary across subjects
    summary = (
        agg.groupby([TREATMENT_VAR, "time_bin", "probe_response"])["proportion"]
        .agg(["mean", "sem"])
        .reset_index()
    )
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    states_to_plot = [s for s in PROBE_RESPONSE_ORDER if s in summary["probe_response"].unique()]
    
    for state in states_to_plot:
        state_color = PROBE_STATE_PALETTE.get(state, "#888888")
        
        for i, treatment in enumerate(["Placebo", "Methylphenidate"]):
            data = summary[(summary["probe_response"] == state) & (summary[TREATMENT_VAR] == treatment)]
            if data.empty:
                continue
            
            x = range(len(data))
            y = data["mean"].values
            
            # Methylphenidate with lower alpha (per request) and different linestyle
            alpha = 1.0 if treatment == "Placebo" else 0.4
            ls = "-" if treatment == "Placebo" else "--"
            label = f"{state} ({treatment})"
            
            ax.plot(x, y, color=state_color, alpha=alpha, linestyle=ls, linewidth=2, 
                    marker='o', markersize=5, label=label)
            
    ax.set_xlabel("Time on Task (Quartiles)", fontsize=12, fontweight='bold')
    ax.set_ylabel("Proportion of Reports", fontsize=12, fontweight='bold')
    ax.set_title("Mental State Dynamics Over Time by Treatment", fontsize=14, fontweight='bold')
    
    # Handle Legend - group by state to avoid clutter
    from matplotlib.lines import Line2D
    legend_elements = []
    for state in states_to_plot:
        legend_elements.append(Line2D([0], [0], color=PROBE_STATE_PALETTE.get(state, "#888888"), 
                                      lw=2, label=state))
    
    treatment_elements = [
        Line2D([0], [0], color="black", lw=2, linestyle="-", label="Placebo"),
        Line2D([0], [0], color="black", lw=2, linestyle="--", alpha=0.4, label="MPH")
    ]
    
    l1 = ax.legend(handles=legend_elements, title="Mind State", loc="upper left", bbox_to_anchor=(1, 1))
    ax.add_artist(l1)
    ax.legend(handles=treatment_elements, title="Treatment", loc="lower left", bbox_to_anchor=(1, 0))
    
    ax.set_xticks(range(len(summary["time_bin"].unique())))
    ax.set_xticklabels(sorted(summary["time_bin"].unique()))
    ax.grid(axis='y', alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    
    plt.tight_layout(pad=0.5)
    plt.subplots_adjust(left=0.08, right=0.8, top=0.92, bottom=0.1)
    
    return fig

def create_time_on_sart_line_plot_all_states(df: pd.DataFrame) -> plt.Figure:
    """
    Line plot showing all mental states across SART blocks (time_on_sart).
    Differentiates mind state by hue and color, and treatment by alpha/linestyle.
    Uses individual probes (1-8) instead of windows for maximum resolution.
    """
    # Use probe-level data
    probe_df = df[df["probe_response"].notna()].copy()
    
    # Sort by time_on_sart within each SART block
    probe_df = probe_df.sort_values(["ID", "session", "task", "sart_order", "time_on_sart"])
    probe_df["sart_block"] = probe_df["task"].astype(str) + "_" + probe_df["sart_order"].astype(str)
    # Get sequential probe number (1-8) within each SART block
    probe_df["probe_sequence_sart"] = probe_df.groupby(["ID", "session", "sart_block"]).cumcount() + 1
    
    # Proportions per subject at each probe position
    agg = (
        probe_df.groupby(["ID", TREATMENT_VAR, "probe_sequence_sart", "probe_response"])
        .size()
        .reset_index(name="count")
    )
    
    totals = (
        agg.groupby(["ID", TREATMENT_VAR, "probe_sequence_sart"])["count"]
        .sum()
        .reset_index(name="total")
    )
    
    agg = agg.merge(totals, on=["ID", TREATMENT_VAR, "probe_sequence_sart"])
    agg["proportion"] = agg["count"] / agg["total"]
    
    summary = (
        agg.groupby([TREATMENT_VAR, "probe_sequence_sart", "probe_response"])["proportion"]
        .agg(["mean", "sem"])
        .reset_index()
    )
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    states_to_plot = [s for s in KEY_MENTAL_STATES if s in summary["probe_response"].unique()]
    
    for state in states_to_plot:
        state_color = PROBE_STATE_PALETTE.get(state, "#888888")
        
        for treatment in ["Placebo", "Methylphenidate"]:
            data = summary[(summary["probe_response"] == state) & (summary[TREATMENT_VAR] == treatment)]
            if data.empty:
                continue
            
            x = data["probe_sequence_sart"].values
            y = data["mean"].values
            
            # MPH with lower alpha and dashed line
            alpha = 1.0 if treatment == "Placebo" else 0.4
            ls = "-" if treatment == "Placebo" else "--"
            
            ax.plot(x, y, color=state_color, alpha=alpha, linestyle=ls, linewidth=2, 
                    marker='o', markersize=5)
            
    ax.set_xlabel("Probe Sequence within SART Block", fontsize=12, fontweight='bold')
    ax.set_ylabel("Proportion of Reports", fontsize=12, fontweight='bold')
    ax.set_title("Mental State Dynamics within SART Blocks (All Probes)", fontsize=14, fontweight='bold')
    
    # Multi-legend setup
    from matplotlib.lines import Line2D
    legend_elements = [Line2D([0], [0], color=PROBE_STATE_PALETTE.get(s, "#888888"), lw=2, label=s) 
                       for s in states_to_plot]
    
    treatment_elements = [
        Line2D([0], [0], color="black", lw=2, linestyle="-", label="Placebo"),
        Line2D([0], [0], color="black", lw=2, linestyle="--", alpha=0.4, label="MPH")
    ]
    
    l1 = ax.legend(handles=legend_elements, title="Mind State", loc="upper left", bbox_to_anchor=(1, 1))
    ax.add_artist(l1)
    ax.legend(handles=treatment_elements, title="Treatment", loc="lower left", bbox_to_anchor=(1, 0))
    
    ax.set_xlim(0.5, 8.5)
    ax.set_xticks(range(1, 9))
    ax.grid(axis='y', alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    
    plt.tight_layout(pad=0.5)
    plt.subplots_adjust(left=0.08, right=0.8, top=0.92, bottom=0.1)
    
    return fig


def create_sart_order_line_per_state(props: pd.DataFrame) -> plt.Figure:
    """
    Line plot of mental-state proportions by SART order × treatment.

    One panel per mental state. X-axis = first vs. second SART block.
    Lines represent MPH and Placebo. Shaded band = 95 % CI across subjects.
    Reveals whether MPH attenuates the vigilance-decrement effect.

    Parameters
    ----------
    props : pd.DataFrame
        Output of compute_proportions_by_sart_order():
        columns ID, treatment, sart_order, probe_response, proportion.

    Returns
    -------
    plt.Figure
    """
    fig, axes = plt.subplots(2, 3, figsize=(10, 5))
    axes_flat = axes.flatten()

    for i, state in enumerate(KEY_MENTAL_STATES):
        ax = axes_flat[i]
        sub = props[props["probe_response"] == state].copy()

        summary = (
            sub.groupby([TREATMENT_VAR, "sart_order"])["proportion"]
            .agg(["mean", "sem"])
            .reset_index()
        )
        for j, (trt, color) in enumerate(
            zip(["Placebo", "Methylphenidate"], TREATMENT_PALETTE)
        ):
            trt_data = summary[summary[TREATMENT_VAR] == trt].sort_values("sart_order")
            if trt_data.empty:
                continue
            x = trt_data["sart_order"].values
            y = trt_data["mean"].values
            se = trt_data["sem"].values
            ax.plot(x, y, marker="o", color=color, lw=2.2, ms=7, zorder=3,
                    label="Placebo" if trt == "Placebo" else "MPH")
            ax.fill_between(x, y - 1.96 * se, y + 1.96 * se,
                            color=color, alpha=0.15, zorder=1)

        state_labels = {
            "on-task": "On-task", "about-task": "About-task",
            "distracted": "Distracted", "deliberate": "Deliberate",
            "spontaneous": "Spontaneous", "blank": "Blank",
        }
        ax.set_title(state_labels.get(state, state), fontsize=11, fontweight="bold")
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["SART 1", "SART 2"], fontsize=10)
        ax.set_xlabel("SART block order", fontsize=10)
        ax.set_ylabel("Mean proportion ± 95% CI", fontsize=10)
        ax.set_xlim(0.7, 2.3)
        ax.spines[["top", "right"]].set_visible(False)

    for j in range(len(KEY_MENTAL_STATES), 6):
        axes_flat[j].set_visible(False)

    import matplotlib.patches as mpatches
    handles = [
        mpatches.Patch(color=TREATMENT_PALETTE[0], label="Placebo"),
        mpatches.Patch(color=TREATMENT_PALETTE[1], label="MPH"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2,
               fontsize=10, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle(
        "Time-on-task: mental-state proportions by SART order × treatment",
        fontsize=12, fontweight="bold", y=1.01,
    )
    plt.tight_layout(pad=0.5)
    plt.subplots_adjust(left=0.05, right=0.98, top=0.98, bottom=0.05)
    return fig


def create_time_on_sart_line_plot_bands(df: pd.DataFrame) -> plt.Figure:
    """
    Create line plot with shaded bands for off-task proportion within SART blocks.
    
    Data is sorted chronologically within each SART block, then binned into
    2-probe windows for stable estimates.
    """
    # Get probe-level data and sort chronologically
    probe_df = df[df["probe_response"].notna()].copy()
    probe_df["is_off_task"] = probe_df["probe_response"] != "on-task"
    
    # Sort by time_on_sart within each SART block, then create bins
    probe_df = probe_df.sort_values(["ID", "session", "task", "sart_order", "time_on_sart"])
    probe_df["sart_block"] = probe_df["task"].astype(str) + "_" + probe_df["sart_order"].astype(str)
    probe_df["probe_sequence_sart"] = probe_df.groupby(["ID", "session", "sart_block"]).cumcount() + 1
    
    # Create 2-probe bins (4 bins per SART block of 8 probes)
    probe_df["probe_bin_sart"] = ((probe_df["probe_sequence_sart"] - 1) // 2) + 1
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for i, treatment in enumerate(["Placebo", "Methylphenidate"]):
        trt_data = probe_df[probe_df[TREATMENT_VAR] == treatment].copy()
        if len(trt_data) == 0:
            continue
        
        # Compute proportions per subject at each SART probe bin
        agg = (
            trt_data.groupby(["ID", "probe_bin_sart"])["is_off_task"]
            .mean()
            .reset_index()
        )
        
        bin_summary = (
            agg.groupby("probe_bin_sart")["is_off_task"]
            .agg(["mean", "sem", "count"])
            .reset_index()
        )
        bin_summary = bin_summary[bin_summary["count"] >= 5]
        
        if len(bin_summary) < 3:
            continue
        
        x = bin_summary["probe_bin_sart"].values
        y = bin_summary["mean"].values
        y_upper = np.clip(y + 1.96 * bin_summary["sem"].values, 0, 1)
        y_lower = np.clip(y - 1.96 * bin_summary["sem"].values, 0, 1)
        
        color = TREATMENT_PALETTE[i]
        ax.plot(x, y, color=color, linewidth=2.5, marker='o', markersize=8,
                label=treatment, zorder=3)
        ax.fill_between(x, y_lower, y_upper, color=color, alpha=0.25, zorder=1)
    
    ax.set_xlabel("Probe bin (within SART block, 2-probe windows)", fontsize=12, fontweight='bold')
    ax.set_ylabel("Off-Task Proportion", fontsize=12, fontweight='bold')
    ax.set_title("Off-Task Reports Over SART Probe Sequence", fontsize=14, fontweight='bold')
    ax.set_xlim(0.5, 4.5)
    ax.set_ylim(0, 1)
    ax.legend(title="Treatment", loc="upper left")
    ax.grid(axis='y', alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    
    plt.tight_layout(pad=0.5)
    plt.subplots_adjust(left=0.08, right=0.98, top=0.95, bottom=0.1)
    
    return fig
# Palette for all mental states — alias of PROBE_STATE_PALETTE for backward compatibility
MENTAL_STATE_PALETTE = PROBE_STATE_PALETTE


def create_time_on_task_line_all_states(df: pd.DataFrame) -> plt.Figure:
    """
    Create line plot showing ALL mental states over probe sequence.
    
    One panel per mental state with 4-probe bins for stable estimates.
    """
    probe_df = df[df["probe_response"].notna()].copy()
    
    # Sort chronologically and create 4-probe bins
    probe_df = probe_df.sort_values(["ID", "session", "time_on_task"])
    probe_df["probe_sequence"] = probe_df.groupby(["ID", "session"]).cumcount() + 1
    probe_df["probe_bin"] = ((probe_df["probe_sequence"] - 1) // 4) + 1
    
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes_flat = axes.flatten()
    
    state_labels = {
        "on-task": "On-task",
        "about-task": "About-task",
        "distracted": "Distracted",
        "deliberate": "Deliberate",
        "spontaneous": "Spontaneous",
        "blank": "Blank",
    }
    
    for i, state in enumerate(KEY_MENTAL_STATES):
        ax = axes_flat[i]
        probe_df["is_state"] = probe_df["probe_response"] == state

        for j, treatment in enumerate(["Placebo", "Methylphenidate"]):
            trt_data = probe_df[probe_df[TREATMENT_VAR] == treatment].copy()
            if len(trt_data) == 0:
                continue

            agg = (
                trt_data.groupby(["ID", "probe_bin"])["is_state"]
                .mean()
                .reset_index()
            )

            bin_summary = (
                agg.groupby("probe_bin")["is_state"]
                .agg(["mean", "sem", "count"])
                .reset_index()
            )
            bin_summary = bin_summary[bin_summary["count"] >= 5]

            if len(bin_summary) < 4:
                continue

            # Map probe_bin 1-4 → 0-3, 5-8 → 5-8 to create visual gap at rest
            raw_x = bin_summary["probe_bin"].values
            x = np.where(raw_x <= 4, raw_x - 1, raw_x)
            y = bin_summary["mean"].values

            color = TREATMENT_PALETTE[j]
            mask1, mask2 = raw_x <= 4, raw_x > 4
            ax.plot(x[mask1], y[mask1], color=color, linewidth=2, marker='o', markersize=5,
                    label="Placebo" if treatment == "Placebo" else "MPH")
            if mask2.any():
                ax.plot(x[mask2], y[mask2], color=color, linewidth=2, marker='o', markersize=5)

        ax.set_title(state_labels.get(state, state), fontsize=11, fontweight="bold",
                     color=MENTAL_STATE_PALETTE.get(state, "black"))
        ax.set_ylabel("Proportion", fontsize=9)
        ax.set_xticks([0, 1, 2, 3, 5, 6, 7, 8])
        ax.set_xticklabels(['Q1','Q2','Q3','Q4','Q5','Q6','Q7','Q8'], fontsize=8, rotation=45)
        ax.set_xlim(-0.5, 8.5)
        ax.set_ylim(0, None)
        ax.grid(axis='y', alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)

        from matplotlib.lines import Line2D as _L2D
        from matplotlib.transforms import blended_transform_factory as _btf
        _tr = _btf(ax.transData, ax.transAxes)
        ax.add_line(_L2D([0, 3.3], [-0.16, -0.16], transform=_tr,
                         color='#888888', lw=0.9, clip_on=False))
        ax.add_line(_L2D([4.7, 8.0], [-0.16, -0.16], transform=_tr,
                         color='#888888', lw=0.9, clip_on=False))
        ax.text(1.5, -0.19, "SART 1", transform=_tr,
                ha='center', va='top', fontsize=8, color='#555555',
                fontweight='bold', clip_on=False)
        ax.text(4.0, -0.19, "rest", transform=_tr,
                ha='center', va='top', fontsize=8, color='#666666',
                style='italic', clip_on=False)
        ax.text(6.5, -0.19, "SART 2", transform=_tr,
                ha='center', va='top', fontsize=8, color='#555555',
                fontweight='bold', clip_on=False)
        ax.add_line(_L2D([4.0, 4.0], [0.97, -0.19], transform=_tr,
                         color='#888888', linestyle=':', linewidth=1.2,
                         alpha=0.75, clip_on=False, zorder=2))

    axes_flat[5].set_visible(False)

    import matplotlib.patches as mpatches
    handles = [
        mpatches.Patch(color=TREATMENT_PALETTE[0], label="Placebo"),
        mpatches.Patch(color=TREATMENT_PALETTE[1], label="MPH"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=10,
               bbox_to_anchor=(0.5, 0.02))

    fig.suptitle("All Mental States Over Probe Sequence", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0.12, 1, 1])
    
    return fig


def create_time_on_sart_line_all_states(df: pd.DataFrame) -> plt.Figure:
    """
    Create line plot showing ALL mental states over SART probe sequence.
    
    One panel per mental state with 2-probe bins for stable estimates.
    """
    # Get probe-level data and sort chronologically
    probe_df = df[df["probe_response"].notna()].copy()
    probe_df = probe_df.sort_values(["ID", "session", "task", "sart_order", "time_on_sart"])
    probe_df["sart_block"] = probe_df["task"].astype(str) + "_" + probe_df["sart_order"].astype(str)
    probe_df["probe_sequence_sart"] = probe_df.groupby(["ID", "session", "sart_block"]).cumcount() + 1
    probe_df["probe_bin_sart"] = ((probe_df["probe_sequence_sart"] - 1) // 2) + 1
    
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes_flat = axes.flatten()
    
    state_labels = {
        "on-task": "On-task",
        "about-task": "About-task",
        "distracted": "Distracted",
        "deliberate": "Deliberate",
        "spontaneous": "Spontaneous",
        "blank": "Blank",
    }
    
    for i, state in enumerate(KEY_MENTAL_STATES):
        ax = axes_flat[i]
        probe_df["is_state"] = probe_df["probe_response"] == state
        
        for j, treatment in enumerate(["Placebo", "Methylphenidate"]):
            trt_data = probe_df[probe_df[TREATMENT_VAR] == treatment].copy()
            if len(trt_data) == 0:
                continue
            
            # Aggregate by probe bin within SART
            agg = (
                trt_data.groupby(["ID", "probe_bin_sart"])["is_state"]
                .mean()
                .reset_index()
            )
            
            bin_summary = (
                agg.groupby("probe_bin_sart")["is_state"]
                .agg(["mean", "sem", "count"])
                .reset_index()
            )
            bin_summary = bin_summary[bin_summary["count"] >= 5]
            
            if len(bin_summary) < 3:
                continue
            
            x = bin_summary["probe_bin_sart"].values
            y = bin_summary["mean"].values
            
            color = TREATMENT_PALETTE[j]
            ax.plot(x, y, color=color, linewidth=2, marker='o', markersize=5,
                    label="Placebo" if treatment == "Placebo" else "MPH")
        
        ax.set_title(state_labels.get(state, state), fontsize=11, fontweight="bold",
                     color=MENTAL_STATE_PALETTE.get(state, "black"))
        ax.set_xlabel("Probe bin (2-probe windows)", fontsize=9)
        ax.set_ylabel("Proportion", fontsize=9)
        ax.set_xlim(0.5, 4.5)
        ax.set_ylim(0, None)
        ax.grid(axis='y', alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    
    axes_flat[5].set_visible(False)
    
    import matplotlib.patches as mpatches
    handles = [
        mpatches.Patch(color=TREATMENT_PALETTE[0], label="Placebo"),
        mpatches.Patch(color=TREATMENT_PALETTE[1], label="MPH"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=10,
               bbox_to_anchor=(0.5, 0.02))
    
    fig.suptitle("All Mental States Over SART Probe Sequence", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    
    return fig


def create_time_on_task_line_all_states_bands(df: pd.DataFrame) -> plt.Figure:
    """
    Create line plot with shaded bands for ALL mental states over probe sequence.
    
    One panel per mental state with 4-probe bins.
    Shows means connected by lines with 95% confidence bands.
    """
    probe_df = df[df["probe_response"].notna()].copy()
    probe_df = probe_df.sort_values(["ID", "session", "time_on_task"])
    probe_df["probe_sequence"] = probe_df.groupby(["ID", "session"]).cumcount() + 1
    probe_df["probe_bin"] = ((probe_df["probe_sequence"] - 1) // 4) + 1
    
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes_flat = axes.flatten()
    
    state_labels = {
        "on-task": "On-task",
        "about-task": "About-task",
        "distracted": "Distracted",
        "deliberate": "Deliberate",
        "spontaneous": "Spontaneous",
        "blank": "Blank",
    }
    
    for i, state in enumerate(KEY_MENTAL_STATES):
        ax = axes_flat[i]
        probe_df["is_state"] = probe_df["probe_response"] == state

        for j, treatment in enumerate(["Placebo", "Methylphenidate"]):
            trt_data = probe_df[probe_df[TREATMENT_VAR] == treatment].copy()
            if len(trt_data) == 0:
                continue

            agg = (
                trt_data.groupby(["ID", "probe_bin"])["is_state"]
                .mean()
                .reset_index()
            )

            bin_summary = (
                agg.groupby("probe_bin")["is_state"]
                .agg(["mean", "sem", "count"])
                .reset_index()
            )
            bin_summary = bin_summary[bin_summary["count"] >= 5]

            if len(bin_summary) < 4:
                continue

            raw_x = bin_summary["probe_bin"].values
            x = np.where(raw_x <= 4, raw_x - 1, raw_x)
            y = bin_summary["mean"].values
            y_upper = np.clip(y + 1.96 * bin_summary["sem"].values, 0, 1)
            y_lower = np.clip(y - 1.96 * bin_summary["sem"].values, 0, 1)

            color = TREATMENT_PALETTE[j]
            mask1, mask2 = raw_x <= 4, raw_x > 4
            ax.plot(x[mask1], y[mask1], color=color, linewidth=2, marker='o', markersize=5,
                    label="Placebo" if treatment == "Placebo" else "MPH")
            ax.fill_between(x[mask1], y_lower[mask1], y_upper[mask1], color=color, alpha=0.25)
            if mask2.any():
                ax.plot(x[mask2], y[mask2], color=color, linewidth=2, marker='o', markersize=5)
                ax.fill_between(x[mask2], y_lower[mask2], y_upper[mask2],
                                color=color, alpha=0.25)

        ax.set_title(state_labels.get(state, state), fontsize=11, fontweight="bold",
                     color=MENTAL_STATE_PALETTE.get(state, "black"))
        ax.set_ylabel("Proportion", fontsize=9)
        ax.set_xticks([0, 1, 2, 3, 5, 6, 7, 8])
        ax.set_xticklabels(['Q1','Q2','Q3','Q4','Q5','Q6','Q7','Q8'], fontsize=8, rotation=45)
        ax.set_xlim(-0.5, 8.5)
        ax.set_ylim(0, None)
        ax.grid(axis='y', alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)

        from matplotlib.lines import Line2D as _L2D
        from matplotlib.transforms import blended_transform_factory as _btf
        _tr = _btf(ax.transData, ax.transAxes)
        ax.add_line(_L2D([0, 3.3], [-0.16, -0.16], transform=_tr,
                         color='#888888', lw=0.9, clip_on=False))
        ax.add_line(_L2D([4.7, 8.0], [-0.16, -0.16], transform=_tr,
                         color='#888888', lw=0.9, clip_on=False))
        ax.text(1.5, -0.19, "SART 1", transform=_tr,
                ha='center', va='top', fontsize=8, color='#555555',
                fontweight='bold', clip_on=False)
        ax.text(4.0, -0.19, "rest", transform=_tr,
                ha='center', va='top', fontsize=8, color='#666666',
                style='italic', clip_on=False)
        ax.text(6.5, -0.19, "SART 2", transform=_tr,
                ha='center', va='top', fontsize=8, color='#555555',
                fontweight='bold', clip_on=False)
        ax.add_line(_L2D([4.0, 4.0], [0.97, -0.19], transform=_tr,
                         color='#888888', linestyle=':', linewidth=1.2,
                         alpha=0.75, clip_on=False, zorder=2))

    axes_flat[5].set_visible(False)

    import matplotlib.patches as mpatches
    handles = [
        mpatches.Patch(color=TREATMENT_PALETTE[0], label="Placebo"),
        mpatches.Patch(color=TREATMENT_PALETTE[1], label="MPH"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=10,
               bbox_to_anchor=(0.5, 0.02))

    fig.suptitle("All Mental States Over Probe Sequence with Confidence Bands",
                 fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0.12, 1, 1])
    
    return fig


def create_time_on_sart_line_all_states_bands(df: pd.DataFrame) -> plt.Figure:
    """
    Create line plot with shaded bands for ALL mental states over SART.
    
    One panel per mental state with 2-probe bins.
    Shows means connected by lines with 95% confidence bands.
    """
    # Get probe-level data and sort chronologically
    probe_df = df[df["probe_response"].notna()].copy()
    probe_df = probe_df.sort_values(["ID", "session", "task", "sart_order", "time_on_sart"])
    probe_df["sart_block"] = probe_df["task"].astype(str) + "_" + probe_df["sart_order"].astype(str)
    probe_df["probe_sequence_sart"] = probe_df.groupby(["ID", "session", "sart_block"]).cumcount() + 1
    probe_df["probe_bin_sart"] = ((probe_df["probe_sequence_sart"] - 1) // 2) + 1
    
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes_flat = axes.flatten()
    
    state_labels = {
        "on-task": "On-task",
        "about-task": "About-task",
        "distracted": "Distracted",
        "deliberate": "Deliberate",
        "spontaneous": "Spontaneous",
        "blank": "Blank",
    }
    
    for i, state in enumerate(KEY_MENTAL_STATES):
        ax = axes_flat[i]
        probe_df["is_state"] = probe_df["probe_response"] == state
        
        for j, treatment in enumerate(["Placebo", "Methylphenidate"]):
            trt_data = probe_df[probe_df[TREATMENT_VAR] == treatment].copy()
            if len(trt_data) == 0:
                continue
            
            # Aggregate by probe bin within SART
            agg = (
                trt_data.groupby(["ID", "probe_bin_sart"])["is_state"]
                .mean()
                .reset_index()
            )
            
            bin_summary = (
                agg.groupby("probe_bin_sart")["is_state"]
                .agg(["mean", "sem", "count"])
                .reset_index()
            )
            bin_summary = bin_summary[bin_summary["count"] >= 5]
            
            if len(bin_summary) < 3:
                continue
            
            x = bin_summary["probe_bin_sart"].values
            y = bin_summary["mean"].values
            y_upper = np.clip(y + 1.96 * bin_summary["sem"].values, 0, 1)
            y_lower = np.clip(y - 1.96 * bin_summary["sem"].values, 0, 1)
            
            color = TREATMENT_PALETTE[j]
            ax.plot(x, y, color=color, linewidth=2, marker='o', markersize=5,
                    label="Placebo" if treatment == "Placebo" else "MPH")
            ax.fill_between(x, y_lower, y_upper, color=color, alpha=0.25)
        
        ax.set_title(state_labels.get(state, state), fontsize=11, fontweight="bold",
                     color=MENTAL_STATE_PALETTE.get(state, "black"))
        ax.set_xlabel("Probe bin (2-probe windows)", fontsize=9)
        ax.set_ylabel("Proportion", fontsize=9)
        ax.set_xlim(0.5, 4.5)
        ax.set_ylim(0, None)
        ax.grid(axis='y', alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    
    axes_flat[5].set_visible(False)
    
    import matplotlib.patches as mpatches
    handles = [
        mpatches.Patch(color=TREATMENT_PALETTE[0], label="Placebo"),
        mpatches.Patch(color=TREATMENT_PALETTE[1], label="MPH"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=10,
               bbox_to_anchor=(0.5, 0.02))
    
    fig.suptitle("All Mental States Over SART Probe Sequence with Confidence Bands", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    
    return fig


def compute_time_on_sart_bins(df: pd.DataFrame, n_bins: int = 4) -> pd.DataFrame:
    """Bin time_on_sart into quartiles for visualization."""
    probe_trials = df[
        (df["distance_to_segment_end"] == 0) & 
        (df["time_on_sart"].notna())
    ].copy()
    
    # Create bins within each session
    probe_trials["time_bin"] = pd.qcut(
        probe_trials["time_on_sart"], 
        q=n_bins, 
        labels=[f"Q{i+1}" for i in range(n_bins)],
        duplicates="drop"
    )
    
    return probe_trials


def create_time_on_sart_line_plot(df: pd.DataFrame, use_bands: bool = False) -> plt.Figure:
    """Create line plot showing proportion of off-task states over time in SART."""
    # Get probe-level data with time bins
    probe_df = compute_time_on_sart_bins(df, n_bins=4)
    
    # Compute off-task proportion (all non-on-task states)
    probe_df["is_off_task"] = probe_df["probe_response"] != "on-task"
    
    # Aggregate by time bin and treatment
    agg = (
        probe_df.groupby(["ID", TREATMENT_VAR, "time_bin"])["is_off_task"]
        .mean()
        .reset_index(name="off_task_proportion")
    )
    
    # Compute mean and SE
    summary = (
        agg.groupby([TREATMENT_VAR, "time_bin"])["off_task_proportion"]
        .agg(["mean", "sem"])
        .reset_index()
    )
    
    fig, ax = plt.subplots(figsize=(8, 5))
    
    for i, treatment in enumerate(["Placebo", "Methylphenidate"]):
        data = summary[summary[TREATMENT_VAR] == treatment]
        if len(data) > 0:
            x = range(len(data))
            y = data["mean"].values
            color = TREATMENT_PALETTE[i]
            if use_bands:
                y_upper = np.clip(y + 1.96 * data["sem"].values, 0, 1)
                y_lower = np.clip(y - 1.96 * data["sem"].values, 0, 1)
                ax.plot(x, y, color=color, linewidth=2.5, marker='o', markersize=8,
                        label=treatment, zorder=3)
                ax.fill_between(x, y_lower, y_upper, color=color, alpha=0.25, zorder=1)
            else:
                ax.errorbar(
                    x, y, yerr=data["sem"].values,
                    label=treatment, color=color,
                    marker='o', markersize=8, linewidth=2, capsize=4
                )
    
    ax.set_xlabel("Time on SART (Quartiles)", fontsize=12, fontweight='bold')
    ax.set_ylabel("Off-Task Proportion", fontsize=12, fontweight='bold')
    ax.set_title("Off-Task Reports Over SART Blocks by Treatment", fontsize=14, fontweight='bold')
    ax.legend(title="Treatment", loc="upper left")
    ax.set_xticks(range(len(summary["time_bin"].unique())))
    ax.set_xticklabels(sorted(summary["time_bin"].unique()))
    ax.grid(axis='y', alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(pad=0.5)
    plt.subplots_adjust(left=0.05, right=0.98, top=0.98, bottom=0.05)
    
    return fig



def create_forest_plot_faceted_by_model(
    csv_path: str, 
    output_path: str,
    title: str = "SART Order Analysis"
) -> Optional[plt.Figure]:
    """Create faceted forest plot with one panel per model."""
    if not os.path.exists(csv_path):
        return None
    
    data = pd.read_csv(csv_path)
    if len(data) == 0:
        return None
    
    # Filter to non-intercept effects
    effects = data[data["effect_type"] != "intercept"].copy()
    if len(effects) == 0:
        return None
    
    # Get unique models
    models = effects["model"].unique()
    n_models = len(models)
    
    fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 8), sharey=False)
    if n_models == 1:
        axes = [axes]
    
    pval_col = "pvalue_corrected" if "pvalue_corrected" in effects.columns else "pvalue"
    
    # Color mapping for effect types
    effect_colors = {
        "treatment": "#42B9B2",
        "sart_order": "#9AC529",
        "time_on_task": "#AB47BC",
        "time_on_sart": "#5C6BC0",
        "interaction": "#F38A31"
    }
    
    for ax_idx, model in enumerate(models):
        ax = axes[ax_idx]
        model_data = effects[effects["model"] == model].copy()
        
        for i, (_, row) in enumerate(model_data.iterrows()):
            estimate = row["estimate"]
            ci_lower = row.get("ci_lower", estimate - 1.96 * row.get("se", 0))
            ci_upper = row.get("ci_upper", estimate + 1.96 * row.get("se", 0))
            is_sig = row[pval_col] < 0.05 if pd.notna(row[pval_col]) else False
            
            effect_type = row.get("effect_type", "treatment")
            color = effect_colors.get(effect_type, "#42B9B2")
            
            alpha = 1.0 if is_sig else 0.4
            linestyle = "-" if is_sig else "--"
            
            ax.plot([ci_lower, ci_upper], [i, i], color=color, 
                    linestyle=linestyle, linewidth=2.5, alpha=alpha)
            marker = "o" if is_sig else "s"
            ax.scatter(estimate, i, color=color, s=100, marker=marker, 
                       zorder=10, alpha=alpha, edgecolors="black", linewidths=1)
        
        ax.axvline(0, color="#666666", linestyle="--", linewidth=1, alpha=0.7)
        ax.set_yticks(range(len(model_data)))
        
        # Clean coefficient names for display
        labels = []
        for _, row in model_data.iterrows():
            coef = row["coefficient"]
            mental_state = row.get("mental_state", "")
            
            # Simplify coefficient names
            label = coef.replace("treatmentmethylphenidate", "MPH")
            label = label.replace("sart_order2", "SART2")
            label = label.replace("time_on_task_z", "Time_Tot")
            label = label.replace("time_on_sart_z", "Time_SART")
            
            # Add mental state if available
            if mental_state and pd.notna(mental_state):
                label = f"{label} ({mental_state})"
            
            labels.append(label)
        
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlabel("Log-odds (95% CI)", fontsize=11)
        ax.set_title(model.replace("_", " ").title(), fontsize=12, fontweight='bold')
        ax.grid(axis="x", alpha=0.3)
        ax.invert_yaxis()
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    
    fig.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
    
    # Add legend dynamically based on what's present
    from matplotlib.lines import Line2D
    legend_elements = []
    
    present_effects = effects["effect_type"].unique()
    if "treatment" in present_effects:
        legend_elements.append(Line2D([0], [0], color="#42B9B2", linewidth=3, label='Treatment'))
    if "sart_order" in present_effects:
        legend_elements.append(Line2D([0], [0], color="#9AC529", linewidth=3, label='SART Order'))
    if "time_on_task" in present_effects:
        legend_elements.append(Line2D([0], [0], color="#AB47BC", linewidth=3, label='Time on Task'))
    if "time_on_sart" in present_effects:
        legend_elements.append(Line2D([0], [0], color="#5C6BC0", linewidth=3, label='Time on SART'))
    if "interaction" in present_effects:
        legend_elements.append(Line2D([0], [0], color="#F38A31", linewidth=3, label='Interaction'))
        
    fig.legend(handles=legend_elements, loc='center right', bbox_to_anchor=(0.99, 0.5), fontsize=11, title="Effect Type")
    
    plt.tight_layout(rect=[0, 0, 0.85, 1])
    
    save_figure(fig, output_path)
    return fig


def create_forest_plot_interaction_model(
    csv_path: str, 
    output_path: str,
    title: str = "Treatment × SART Order Interaction"
) -> Optional[plt.Figure]:
    """Create forest plot for interaction model only, grouped by mental state."""
    if not os.path.exists(csv_path):
        return None
    
    data = pd.read_csv(csv_path)
    if len(data) == 0:
        return None
    
    # Filter to non-intercept effects
    effects = data[data["effect_type"] != "intercept"].copy()
    if len(effects) == 0:
        return None
    
    # Sort by effect type and mental state
    effect_order = {"treatment": 0, "sart_order": 1, "time_on_task": 2, "time_on_sart": 3, "interaction": 4}
    effects["effect_order"] = effects["effect_type"].map(effect_order)
    effects = effects.sort_values(["effect_order", "mental_state"]).reset_index(drop=True)
    
    fig, ax = plt.subplots(figsize=(10, max(6, len(effects) * 0.4)))
    
    pval_col = "pvalue_corrected" if "pvalue_corrected" in effects.columns else "pvalue"
    
    effect_colors = {
        "treatment": "#42B9B2",
        "sart_order": "#9AC529",
        "time_on_task": "#AB47BC",
        "time_on_sart": "#5C6BC0",
        "interaction": "#F38A31"
    }
    
    for i, (_, row) in enumerate(effects.iterrows()):
        estimate = row["estimate"]
        ci_lower = row.get("ci_lower", estimate - 1.96 * row.get("se", 0))
        ci_upper = row.get("ci_upper", estimate + 1.96 * row.get("se", 0))
        is_sig = row[pval_col] < 0.05 if pd.notna(row[pval_col]) else False
        
        effect_type = row.get("effect_type", "treatment")
        color = effect_colors.get(effect_type, "#42B9B2")
        
        alpha = 1.0 if is_sig else 0.4
        linestyle = "-" if is_sig else "--"
        
        ax.plot([ci_lower, ci_upper], [i, i], color=color, 
                linestyle=linestyle, linewidth=2.5, alpha=alpha)
        marker = "o" if is_sig else "s"
        ax.scatter(estimate, i, color=color, s=100, marker=marker, 
                   zorder=10, alpha=alpha, edgecolors="black", linewidths=1)
    
    ax.axvline(0, color="#666666", linestyle="--", linewidth=1, alpha=0.7)
    ax.set_yticks(range(len(effects)))
    
    # Create labels with mental state info
    labels = []
    for _, row in effects.iterrows():
        coef = row["coefficient"]
        ms = row.get("mental_state", "")
        effect = row.get("effect_type", "")
        
        # Simplify
        label = coef.replace("treatmentmethylphenidate", "MPH")
        label = label.replace("sart_order2", "SART2")
        label = label.replace("time_on_task_z", "Time_Tot")
        label = label.replace("time_on_sart_z", "Time_SART")
        
        # Always include mental state if available
        if ms and pd.notna(ms):
            label = f"{label} ({ms})"
        else:
            # If no mental state, try to extract from coefficient
            if ":1" in coef:
                label = f"{label} (about_task)"
            elif ":2" in coef:
                label = f"{label} (distracted)"
            elif ":3" in coef:
                label = f"{label} (iTUT)"
            elif ":4" in coef:
                label = f"{label} (uTUT)"
            elif ":5" in coef:
                label = f"{label} (mind_blanking)"
        
        labels.append(label)
    
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Log-odds (95% CI)", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(axis="x", alpha=0.3)
    ax.invert_yaxis()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    
    # Add legend dynamically based on what's present
    from matplotlib.lines import Line2D
    legend_elements = []
    
    present_effects = effects["effect_type"].unique()
    if "treatment" in present_effects:
        legend_elements.append(Line2D([0], [0], color="#42B9B2", linewidth=3, label='Treatment'))
    if "sart_order" in present_effects:
        legend_elements.append(Line2D([0], [0], color="#9AC529", linewidth=3, label='SART Order'))
    if "time_on_task" in present_effects:
        legend_elements.append(Line2D([0], [0], color="#AB47BC", linewidth=3, label='Time on Task'))
    if "time_on_sart" in present_effects:
        legend_elements.append(Line2D([0], [0], color="#5C6BC0", linewidth=3, label='Time on SART'))
    if "interaction" in present_effects:
        legend_elements.append(Line2D([0], [0], color="#F38A31", linewidth=3, label='Interaction'))
        
    ax.legend(handles=legend_elements, loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=10, title="Effect Type")
    
    plt.tight_layout(pad=0.5)
    plt.subplots_adjust(left=0.05, right=0.98, top=0.98, bottom=0.05)
    save_figure(fig, output_path)
    return fig


# =============================================================================
# MEGA-COMBINED FIGURE
# =============================================================================

def create_mega_combined_figure(figures_dir: str) -> Optional[plt.Figure]:
    """
    Compose a mega-combined overview figure from existing combined PNG files.

    Layout — 3 columns × 6 rows:
    - Row 0 (large): mindstate temporal GEE combined plots
    - Rows 1-4 (small): one row per performance metric

    Columns (left→right): time_on_task | time_on_sart | sart_order_x_time_on_sart

    Parameters
    ----------
    figures_dir : str
        Root figures directory containing ``mindstate/`` and ``performance/``
        subdirectories.

    Returns
    -------
    matplotlib.figure.Figure or None
        The composed figure, or None if no source images are found.
    """
    import matplotlib.image as mpimg

    _ms = os.path.join(figures_dir, "mindstate")
    _pf = os.path.join(figures_dir, "performance")

    METRICS = [
        ("rtcv",             "RTCV"),
        ("commission_rate",  "Commission Rate"),
        ("omission_rate",    "Omission Rate"),
        ("vtc_out_zone",     "VTC Out-Zone"),
    ]

    COLS = [
        ("time_on_task",              "Time-on-Task"),
        ("time_on_sart",              "Time-on-SART"),
        ("sart_order_x_time_on_sart", "Block × SART Time"),
    ]

    mindstate_paths = {
        "time_on_task": os.path.join(
            _ms, "time_on_task", "combined_temporal_gee_time_on_task.png"),
        "time_on_sart": os.path.join(
            _ms, "time_on_sart", "combined_temporal_gee_time_on_sart.png"),
        "sart_order_x_time_on_sart": os.path.join(
            _ms, "sart_order_x_time_on_sart",
            "combined_temporal_gee_sart_order_x_time_on_sart.png"),
    }

    perf_paths = {}
    for metric, _ in METRICS:
        perf_paths[metric] = {
            "time_on_task": os.path.join(
                _pf, metric, "time_on_task",
                f"combined_temporal_lmm_{metric}_time_on_task.png"),
            "time_on_sart": os.path.join(
                _pf, metric, "time_on_sart",
                f"combined_temporal_lmm_{metric}_time_on_sart.png"),
            "sart_order_x_time_on_sart": os.path.join(
                _pf, metric, "sart_order_x_time_on_sart",
                f"combined_block_x_time_lmm_{metric}.png"),
        }

    if not any(os.path.exists(p) for p in mindstate_paths.values()):
        print("  ⚠ No mindstate combined plots found — skipping mega-combined figure")
        return None

    n_cols = len(COLS)
    n_rows = 1 + len(METRICS)
    height_ratios = [2.5] + [0.8] * len(METRICS)

    fig_w = 24
    fig_h = sum(height_ratios) * 2.15   # condensed vs. the previous 2.5x scale

    fig, axes = plt.subplots(
        n_rows, n_cols,
        gridspec_kw={
            "height_ratios": height_ratios, "hspace": 0.018, "wspace": 0.012,
            # margins pulled in tight — bbox_inches="tight" on save only trims
            # the outer perimeter, so dead space between rows must be closed here
            "left": 0.028, "right": 0.995, "top": 0.965, "bottom": 0.006,
        },
        figsize=(fig_w, fig_h),
    )

    def _place(ax: plt.Axes, path: str, ylabel: Optional[str] = None) -> None:
        if os.path.exists(path):
            img = mpimg.imread(path)
            ax.imshow(img, aspect="auto")
        else:
            ax.text(0.5, 0.5, "not yet generated", ha="center", va="center",
                    transform=ax.transAxes, fontsize=10, color="#bbbbbb",
                    style="italic")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        if ylabel is not None:
            ax.set_ylabel(ylabel, fontsize=13, rotation=90, labelpad=4,
                          va="center", fontweight="bold")

    # Row 0: mindstate — add panel letters A, B, C
    for ci, (col_key, col_label) in enumerate(COLS):
        _place(axes[0, ci], mindstate_paths[col_key],
               ylabel="Mental State (GEE)" if ci == 0 else None)
        panel_letter = chr(65 + ci)  # A, B, C
        axes[0, ci].set_title(f"({panel_letter}) {col_label}", fontsize=16, pad=5, fontweight="bold")

    # Rows 1-4: performance metrics — add panel letters D-O
    for ri, (metric, metric_label) in enumerate(METRICS, start=1):
        for ci, (col_key, _) in enumerate(COLS):
            panel_letter = chr(68 + (ri-1)*3 + ci)  # D-F, G-I, J-L, M-O
            _place(axes[ri, ci], perf_paths[metric][col_key],
                   ylabel=metric_label if ci == 0 else None)
            # Add subtle panel label in corner
            axes[ri, ci].text(0.015, 0.97, f"({panel_letter})", transform=axes[ri, ci].transAxes,
                            fontsize=10.5, fontweight='bold', va='top', ha='left',
                            bbox=dict(boxstyle='round,pad=0.25', facecolor='white', alpha=0.75,
                                      edgecolor='none'))

    fig.patch.set_facecolor("white")
    return fig


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Run time-on-task analysis visualization pipeline."""
    print("=" * 80)
    print(f"{ANALYSIS_NAME.upper()}")
    print("=" * 80)
    
    # Create output directories
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(STATS_DIR, exist_ok=True)

    # Figure subdirectories organised by DV type and model
    _MS = os.path.join(FIGURES_DIR, "mindstate")
    _EXPL = os.path.join(_MS, "exploratory")
    for _d in [
        _EXPL,
        os.path.join(_MS, "sart_order"),
        os.path.join(_MS, "time_on_task"),
        os.path.join(_MS, "time_on_sart"),
        os.path.join(_MS, "sart_order_x_time_on_sart"),
        os.path.join(FIGURES_DIR, "combined"),
    ]:
        os.makedirs(_d, exist_ok=True)
    
    # 1. Load unified probe data for rainclouds and proportional analysis
    df_probes = load_data(data_type="probe")

    if "sart_order" not in df_probes.columns or df_probes["sart_order"].isna().all():
        print("  ⚠ No SART order data available in unified dataset")
        return
    
    # 2. Compute proportions and effects for visualizations (from probe data)
    print("\nComputing proportions and effects...")
    props = compute_proportions_by_sart_order(df_probes)
    effects = compute_sart_order_effect(props)
    
    # Simple treatment proportions for GEE plots (fix NameError later)
    counts_tr = (
        df_probes.groupby(["ID", TREATMENT_VAR, "probe_response"])
        .size()
        .reset_index(name="count")
    )
    totals_tr = counts_tr.groupby(["ID", TREATMENT_VAR])["count"].sum().reset_index(name="total")
    props_treatment = counts_tr.merge(totals_tr, on=["ID", TREATMENT_VAR])
    props_treatment["proportion"] = props_treatment["count"] / props_treatment["total"]

    # Save intermediate results for inspectability
    props.to_csv(os.path.join(STATS_DIR, "proportions_by_sart_order.csv"), index=False)
    effects.to_csv(os.path.join(STATS_DIR, "sart_order_effects.csv"), index=False)
    
    # 3. Load unified trial data for line plots (continuous time effects)
    df_trials = load_data(data_type="trial")
    
    # 4. Generate visualizations
    print("\nGenerating visualizations...")
    
    # Filter to key mental states
    plot_props = props[props["probe_response"].isin(KEY_MENTAL_STATES)].copy()
    
    # A. SART order raincloud grid
    fig = create_sart_order_raincloud_grid(plot_props, KEY_MENTAL_STATES)
    save_figure(fig, os.path.join(_EXPL, "raincloud_sart_order"))
    plt.close(fig)
    print("  ✓ SART order raincloud grid")

    # B. Treatment raincloud grid (simple effect)
    fig = create_treatment_raincloud_grid(plot_props, KEY_MENTAL_STATES)
    save_figure(fig, os.path.join(_EXPL, "raincloud_treatment"))
    plt.close(fig)
    print("  ✓ Treatment raincloud grid")

    # C. Interaction raincloud grid (treatment × sart_order)
    fig = create_interaction_raincloud_grid(plot_props, KEY_MENTAL_STATES)
    save_figure(fig, os.path.join(_EXPL, "raincloud_interaction"))
    plt.close(fig)
    print("  ✓ Interaction raincloud grid")

    # D. SART order effect violin plot
    fig = create_sart_order_effect_plot(effects)
    save_figure(fig, os.path.join(_EXPL, "sart_order_effect_violin"))
    plt.close(fig)
    print("  ✓ SART order effect violin plot")

    # E. Continuous time-on-task line plot (error bars) + band version
    fig = create_time_on_task_line_plot(df_trials, use_bands=False)
    save_figure(fig, os.path.join(_EXPL, "time_on_task_line"))
    plt.close(fig)
    print("  ✓ Continuous time-on-task line plot (error bars)")

    fig = create_time_on_task_line_plot(df_trials, use_bands=True)
    save_figure(fig, os.path.join(_EXPL, "time_on_task_line_band"))
    plt.close(fig)
    print("  ✓ Continuous time-on-task line plot (bands)")

    # F. Continuous time-on-sart line plot (error bars) + band version
    fig = create_time_on_sart_line_plot(df_trials, use_bands=False)
    save_figure(fig, os.path.join(_EXPL, "time_on_sart_line"))
    plt.close(fig)
    print("  ✓ Continuous time-on-sart line plot (error bars)")

    fig = create_time_on_sart_line_plot(df_trials, use_bands=True)
    save_figure(fig, os.path.join(_EXPL, "time_on_sart_line_band"))
    plt.close(fig)
    print("  ✓ Continuous time-on-sart line plot (bands)")

    # G. Per-state line plot: SART order × treatment
    fig = create_sart_order_line_per_state(plot_props)
    save_figure(fig, os.path.join(_EXPL, "sart_order_line_per_state"))
    plt.close(fig)
    print("  ✓ SART order line plot per state")
    
    # I. NEW: All mental states over time (one panel per state)
    fig = create_time_on_task_line_all_states(df_trials)
    save_figure(fig, os.path.join(_EXPL, "time_on_task_all_states"))
    plt.close(fig)
    print("  ✓ All mental states over time")

    fig = create_time_on_sart_line_all_states(df_trials)
    save_figure(fig, os.path.join(_EXPL, "time_on_sart_all_states"))
    plt.close(fig)
    print("  ✓ All mental states over SART time")

    # NEW Colored state line plots (USE df_probes to avoid trial-count artifacts)
    fig = create_time_on_task_state_line_plot(df_probes)
    save_figure(fig, os.path.join(_EXPL, "time_on_task_state_colored"))
    plt.close(fig)
    print("  ✓ Colored mind-state line plot (time_on_task)")

    fig = create_time_on_sart_line_plot_all_states(df_probes)
    save_figure(fig, os.path.join(_EXPL, "time_on_sart_state_colored"))
    plt.close(fig)
    print("  ✓ Colored mind-state line plot (time_on_sart)")
    
    # 5. Save probe-level data with time features for R continuous analyses.
    # Probe data (one row per probe) already carries time_on_task and time_on_sart,
    # so this is the correct unit of analysis for the GEE — not the full trial data.
    trial_csv = os.path.join(STATS_DIR, "trial_level_data.csv")
    probe_cols = [c for c in ["ID", TREATMENT_VAR, "sart_order", "probe_response",
                               "time_on_task", "time_on_sart"]
                  if c in df_probes.columns]
    df_probes[probe_cols].to_csv(trial_csv, index=False)
    print("  ✓ Probe-level data saved for R continuous analyses")

    # 6. Canonical stepped forest plots from R results
    def _load_stepped_forest(subdir: str, formula_strings: dict, title: str, out_name: str):
        fig_subdir = os.path.join(_MS, subdir)
        os.makedirs(fig_subdir, exist_ok=True)
        coef_csv = os.path.join(STATS_DIR, subdir, "all_coefficients.csv")
        lrt_csv  = os.path.join(STATS_DIR, subdir, "model_comparison.csv")
        if not os.path.exists(coef_csv):
            print(f"  ⚠ No R results for {subdir} — run 07_time_on_task_analysis.R first")
            return
        coefs = normalize_gee_results(pd.read_csv(coef_csv))
        lrt   = (normalize_gee_model_comparison(pd.read_csv(lrt_csv))
                 if os.path.exists(lrt_csv) else None)
        fig = create_stepped_forest_plot(
            coefs, title, lrt_results=lrt, formula_strings=formula_strings,
        )
        if fig:
            save_figure(fig, os.path.join(fig_subdir, out_name))
            plt.close(fig)
            print(f"  ✓ Forest plot: {out_name}")

        # Combined winning GEE plot
        fig_comb = create_combined_winning_gee_plot(
            props=props_treatment,
            gee_df=coefs,
            lrt_df=lrt,
            treatment_var=TREATMENT_VAR,
            state_order=PROBE_RESPONSE_ORDER,
            reference="on-task"
        )
        if fig_comb:
            save_figure(fig_comb, os.path.join(fig_subdir, f"combined_gee_{subdir}_winning"))
            plt.close(fig_comb)
            print(f"  ✓ Combined winning GEE plot: {subdir}")

        # Temporal Facet + Forest Combined Plot
        if subdir in ["time_on_task", "time_on_sart"]:
            print(f"  → Generating temporal-GEE combined plot for {subdir}...")
            fig_temp = create_combined_time_on_task_plot(
                df=df_probes,
                gee_df=coefs,
                lrt_df=lrt,
                probe_state_palette=PROBE_STATE_PALETTE,
                treatment_var=TREATMENT_VAR,
                state_order=KEY_MENTAL_STATES,
                mode=subdir
            )
            save_figure(fig_temp, os.path.join(fig_subdir, f"combined_temporal_gee_{subdir}"))
            plt.close(fig_temp)
            print(f"  ✓ Combined temporal-GEE plot: {subdir}")

    _load_stepped_forest(
        "sart_order", FORMULA_STRINGS_SART,
        f"{ANALYSIS_NAME}: SART Order (categorical)",
        "forest_sart_order_stepped",
    )
    _load_stepped_forest(
        "time_on_task", FORMULA_STRINGS_TOT,
        f"{ANALYSIS_NAME}: Time-on-Task (continuous)",
        "forest_time_on_task_stepped",
    )
    _load_stepped_forest(
        "time_on_sart", FORMULA_STRINGS_TOS,
        f"{ANALYSIS_NAME}: Time-on-SART (continuous)",
        "forest_time_on_sart_stepped",
    )

    # Analysis D: block × SART time — stepped forest + combined temporal plot
    _bxt_dir = os.path.join(_MS, "sart_order_x_time_on_sart")
    bxt_coef_csv = os.path.join(STATS_DIR, "sart_order_x_time_on_sart", "all_coefficients.csv")
    bxt_lrt_csv  = os.path.join(STATS_DIR, "sart_order_x_time_on_sart", "model_comparison.csv")
    # The combined plot's additive/interaction SART-order forests (G/H) read
    # the PREREGISTERED categorical sart_order model (H1a), not the compound
    # one — see create_combined_block_x_time_gee_plot docstring.
    so_coef_csv = os.path.join(STATS_DIR, "sart_order", "all_coefficients.csv")
    if os.path.exists(bxt_coef_csv) and os.path.exists(so_coef_csv):
        bxt_coefs = normalize_gee_results(pd.read_csv(bxt_coef_csv))
        bxt_lrt   = (normalize_gee_model_comparison(pd.read_csv(bxt_lrt_csv))
                     if os.path.exists(bxt_lrt_csv) else None)
        so_coefs  = normalize_gee_results(pd.read_csv(so_coef_csv))
        fig_bxt = create_stepped_forest_plot(
            bxt_coefs,
            f"{ANALYSIS_NAME}: Block × SART Time",
            lrt_results=bxt_lrt,
            formula_strings=FORMULA_STRINGS_BXT,
        )
        if fig_bxt:
            save_figure(fig_bxt, os.path.join(_bxt_dir, "forest_sart_order_x_time_on_sart_stepped"))
            plt.close(fig_bxt)
            print("  ✓ Forest plot: forest_sart_order_x_time_on_sart_stepped")

        print("  → Generating combined block×time GEE plot...")
        fig_bxt_comb = create_combined_block_x_time_gee_plot(
            df=df_probes,
            gee_df=bxt_coefs,
            lrt_df=bxt_lrt,
            probe_state_palette=PROBE_STATE_PALETTE,
            sart_order_gee_df=so_coefs,
            treatment_var=TREATMENT_VAR,
            state_order=KEY_MENTAL_STATES,
        )
        save_figure(fig_bxt_comb, os.path.join(_bxt_dir, "combined_temporal_gee_sart_order_x_time_on_sart"))
        plt.close(fig_bxt_comb)
        print("  ✓ Combined temporal-GEE plot: sart_order_x_time_on_sart")
    else:
        print("  ⚠ No R results for sart_order_x_time_on_sart/sart_order — run 07_time_on_task_analysis.R first")

    # 7. Mega-combined overview figure
    print("\nGenerating mega-combined overview figure...")
    fig_mega = create_mega_combined_figure(FIGURES_DIR)
    if fig_mega is not None:
        _combined_dir = os.path.join(FIGURES_DIR, "combined")
        save_figure(fig_mega, os.path.join(_combined_dir, "mega_combined_overview"))
        plt.close(fig_mega)
        print("  ✓ Mega-combined overview figure saved")

    # 8. Generate report
    print("\nGenerating report...")
    generate_subjective_probe_report(
        report_path=REPORT_PATH,
        n_initial=None,
        n_removed=None,
        n_final=None,
        removal_reasons=None,
        analyses_run=[ANALYSIS_NAME],
        output_dir=OUTPUT_DIR,
        figures_dir=FIGURES_DIR,
        stats_dir=STATS_DIR,
        parameters={
            "treatment_variable": TREATMENT_VAR,
            "min_probe_responses": MIN_PROBE_RESPONSES,
            "key_mental_states": ", ".join(KEY_MENTAL_STATES),
            "hypothesis": "H1a: Reduced Time-on-Task Effect",
        }
    )
    
    print("\n" + "=" * 80)
    print(f"✓ {ANALYSIS_NAME.upper()} COMPLETE")
    print(f"  Outputs: {OUTPUT_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    main()
