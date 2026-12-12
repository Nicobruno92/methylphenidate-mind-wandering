#!/usr/bin/env python3
"""
08 - Modality Analysis (H1b)
============================

Analyzes modality-specific effects of treatment on mental state reports.

Preregistered Hypothesis H1b: Modality-Specific Effects
    Tests if the effects of methylphenidate on mental state occurrences
    are more pronounced for the visual SART than the auditory SART.

Statistical companion: 08_modality_analysis.R (multinomial GEE with Wald tests)

Model comparison (stepped):
    M0: mental_state ~ treatment
    M1: mental_state ~ treatment + modality
    M2: mental_state ~ treatment * modality

Outputs:
    - Raincloud plots: Mental states by treatment (simple effect)
    - Raincloud plots: Mental states by modality (simple effect)
    - Raincloud plots: Treatment × modality interaction (hue)
    - Forest plots: Faceted by model for stepped comparison
    - CSV: Descriptive statistics, model results
    - TXT: Raw model outputs
"""

import os
import sys
from pathlib import Path
from typing import List

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils import (
    MODALITY_OUTPUT_DIR, MODALITY_FIGURES_DIR, MODALITY_STATS_DIR, MODALITY_REPORT,
    PROBE_RESPONSE_ORDER, KEY_MENTAL_STATES, MIN_PROBE_RESPONSES, TREATMENT_PALETTE,
    COLORS,
    load_unified_probe_data,
    save_figure, create_stepped_forest_plot,
    generate_subjective_probe_report,
    filter_participants,
    normalize_gee_results,
)
from utils.plotting import (
    create_barplot_scatter_plot, create_boxplot_with_strip,
    create_barplot_scatter_by_treatment, create_boxplot_by_treatment,
    create_combined_winning_gee_plot, ABOUT_TASK_COLOR,
)


# =============================================================================
# CONFIGURATION
# =============================================================================

OUTPUT_DIR = MODALITY_OUTPUT_DIR
FIGURES_DIR = MODALITY_FIGURES_DIR
STATS_DIR = MODALITY_STATS_DIR
REPORT_PATH = MODALITY_REPORT

ANALYSIS_NAME = "Modality Analysis (H1b)"
TREATMENT_VAR = "treatment"  # Actual drug received
MODALITY_VAR = "task"  # sartvisual vs sartauditiva

# Modality palette (Auditory vs Visual)
MODALITY_PALETTE = ["#9AC529", "#F38A31"]  # Green for Auditory, Orange for Visual
MODALITY_LABELS = {"sartauditiva": "Auditory", "sartvisual": "Visual"}

# Formula strings shown in stepped forest plot panel titles
FORMULA_STRINGS = {
    "M0_treatment":   "P(state) ~ treatment",
    "M1_additive":    "P(state) ~ treatment + modality",
    "M2_interaction": "P(state) ~ treatment × modality",
}


# =============================================================================
# DATA LOADING
# =============================================================================

def load_data() -> pd.DataFrame:
    """Load unified probe data with modality (task) information."""
    print("Loading preprocessed unified probe data...")
    df = load_unified_probe_data()
    
    # Standardize modality labels if not already done in preprocessing
    if "modality" not in df.columns and MODALITY_VAR in df.columns:
        df["modality"] = df[MODALITY_VAR].map(MODALITY_LABELS)
    
    print(f"  Loaded {len(df)} probe observations, {df['ID'].nunique()} participants")
    return df


# =============================================================================
# ANALYSIS FUNCTIONS
# =============================================================================

def compute_proportions_by_modality(df: pd.DataFrame) -> pd.DataFrame:
    """Compute mental state proportions per subject, treatment, and modality."""
    counts = (
        df.groupby(["ID", TREATMENT_VAR, "modality", "probe_response"])
        .size()
        .reset_index(name="count")
    )
    
    totals = (
        counts.groupby(["ID", TREATMENT_VAR, "modality"])["count"]
        .sum()
        .reset_index(name="total")
    )
    
    props = counts.merge(totals, on=["ID", TREATMENT_VAR, "modality"])
    props["proportion"] = props["count"] / props["total"]
    
    return props


def compute_proportions_by_treatment(df: pd.DataFrame) -> pd.DataFrame:
    """Compute mental state proportions per subject and treatment."""
    counts = (
        df.groupby(["ID", TREATMENT_VAR, "probe_response"])
        .size()
        .reset_index(name="count")
    )
    
    totals = (
        counts.groupby(["ID", TREATMENT_VAR])["count"]
        .sum()
        .reset_index(name="total")
    )
    
    props = counts.merge(totals, on=["ID", TREATMENT_VAR])
    props["proportion"] = props["count"] / props["total"]
    
    return props


def compute_proportions_collapsed_modality(df: pd.DataFrame) -> pd.DataFrame:
    """Compute mental state proportions per subject and modality."""
    counts = (
        df.groupby(["ID", "modality", "probe_response"])
        .size()
        .reset_index(name="count")
    )
    
    totals = (
        counts.groupby(["ID", "modality"])["count"]
        .sum()
        .reset_index(name="total")
    )
    
    props = counts.merge(totals, on=["ID", "modality"])
    props["proportion"] = props["count"] / props["total"]
    
    return props


def compute_modality_effect(props: pd.DataFrame) -> pd.DataFrame:
    """Compute within-subject modality effect (Visual - Auditory)."""
    pivot = props.pivot_table(
        index=["ID", TREATMENT_VAR, "probe_response"],
        columns="modality",
        values="proportion",
        fill_value=0
    ).reset_index()
    
    if "Visual" in pivot.columns and "Auditory" in pivot.columns:
        pivot["modality_effect"] = pivot["Visual"] - pivot["Auditory"]
    
    return pivot


# =============================================================================
# VISUALIZATION
# =============================================================================

def create_treatment_raincloud_grid(
    props: pd.DataFrame,
    mental_states: List[str],
    ncols: int = 3
) -> plt.Figure:
    """
    Create grid of raincloud plots showing treatment effect per mental state.

    Parameters
    ----------
    props : pd.DataFrame
        Proportions data.
    mental_states : List[str]
        Mental states to plot.
    ncols : int
        Number of columns in grid.

    Returns
    -------
    plt.Figure
        Figure object.
    """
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
    plt.tight_layout()
    return fig


def create_modality_raincloud_grid(
    props: pd.DataFrame,
    mental_states: List[str],
    ncols: int = 3
) -> plt.Figure:
    """
    Create grid of raincloud plots showing modality effect per mental state.

    Parameters
    ----------
    props : pd.DataFrame
        Proportions data.
    mental_states : List[str]
        Mental states to plot.
    ncols : int
        Number of columns in grid.

    Returns
    -------
    plt.Figure
        Figure object.
    """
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
                x="modality",
                y="proportion",
                data=state_data,
                ax=ax,
                palette=MODALITY_PALETTE,
                bw=0.2,
                width_viol=0.6,
                alpha=0.65,
                dodge=False,
                pointplot=True,
                move=0.2,
                order=["Auditory", "Visual"]
            )
        ax.set_title(state.upper(), fontsize=11, fontweight='bold')
        ax.set_xlabel('')
        ax.set_ylabel('Proportion')
    
    for i in range(len(mental_states), len(axes)):
        axes[i].set_visible(False)
    
    fig.suptitle('Mental State Proportions by Modality', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig


def create_interaction_raincloud_grid(
    props: pd.DataFrame,
    mental_states: List[str],
    ncols: int = 3
) -> plt.Figure:
    """
    Create grid showing treatment × modality interaction per mental state.

    Parameters
    ----------
    props : pd.DataFrame
        Proportions data with treatment and modality.
    mental_states : List[str]
        Mental states to plot.
    ncols : int
        Number of columns in grid.

    Returns
    -------
    plt.Figure
        Figure object.
    """
    import ptitprince as pt
    
    nrows = int(np.ceil(len(mental_states) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4 * nrows))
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
                hue="modality",
                data=state_data,
                ax=ax,
                palette=MODALITY_PALETTE,
                bw=0.2,
                width_viol=0.5,
                alpha=0.65,
                dodge=True,
                pointplot=True,
                move=0.2,
                hue_order=["Auditory", "Visual"]
            )
            ax.legend(title="", loc="upper right", fontsize=8)
        ax.set_title(state.upper(), fontsize=11, fontweight='bold')
        ax.set_xlabel('')
        ax.set_ylabel('Proportion')
    
    for i in range(len(mental_states), len(axes)):
        axes[i].set_visible(False)
    
    fig.suptitle('Treatment × Modality Interaction', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout(pad=0.5)
    plt.subplots_adjust(left=0.05, right=0.98, top=0.98, bottom=0.05)
    return fig


def create_modality_effect_plot(effect_df: pd.DataFrame) -> plt.Figure:
    """
    Create violin plot showing modality effect by treatment.

    Parameters
    ----------
    effect_df : pd.DataFrame
        Dataframe with modality_effect column.

    Returns
    -------
    plt.Figure
        Figure object.
    """
    plot_df = effect_df[effect_df["probe_response"].isin(PROBE_RESPONSE_ORDER)].copy()
    plot_df["probe_response"] = pd.Categorical(
        plot_df["probe_response"], 
        categories=PROBE_RESPONSE_ORDER, 
        ordered=True
    )
    plot_df = plot_df.sort_values("probe_response")
    
    fig, ax = plt.subplots(figsize=(8, 4))
    
    sns.violinplot(
        data=plot_df, x="probe_response", y="modality_effect",
        hue=TREATMENT_VAR, hue_order=["Placebo", "Methylphenidate"],
        palette=TREATMENT_PALETTE, alpha=0.3, inner=None, ax=ax, split=True
    )
    
    ax.axhline(0, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
    ax.set_xlabel("Mental State", fontsize=12, fontweight='bold')
    ax.set_ylabel("Modality Effect\n(Visual - Auditory)", fontsize=12, fontweight='bold')
    ax.set_title("Modality Effect by Treatment", fontsize=14, fontweight='bold')
    ax.legend(title="Treatment", loc="upper right")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    return fig


def create_modality_dots_per_state(props: pd.DataFrame) -> plt.Figure:
    """
    Dot plot with 95 % CI comparing Placebo vs MPH by task modality.

    One panel per mental state, colored by that state's canonical NPG color
    (matches Analysis/08_cross_marker_reversal's state_palette). Within a
    panel, Auditory and Visual share one Placebo/MPH x-axis (2 clusters,
    not 4 separate columns), offset by a small amount so their markers
    nearly overlap rather than reading as separate columns. Treatment is
    encoded by marker fill (solid = MPH, hollow = Placebo) and modality by
    marker shape (circle = Auditory, square = Visual) — color is reserved
    entirely for "which mental state is this panel." Dotted connector
    lines link Placebo -> MPH within the same modality (Auditory to
    Auditory, Visual to Visual), tracing the treatment effect separately
    per modality.

    Parameters
    ----------
    props : pd.DataFrame
        Output of compute_proportions_by_modality():
        columns ID, treatment, modality, probe_response, proportion.

    Returns
    -------
    plt.Figure
    """
    treatment_x = {"Placebo": 0.0, "Methylphenidate": 1.0}
    modality_offset = 0.05  # half-gap between Auditory/Visual within one treatment cluster
    modality_dx = {"Auditory": -modality_offset, "Visual": modality_offset}
    modality_marker = {"Auditory": "o", "Visual": "s"}
    state_labels = {
        "on-task": "On-task", "about-task": "About-task",
        "distracted": "Distracted", "deliberate": "Deliberate",
        "spontaneous": "Spontaneous", "blank": "Blank",
    }
    state_colors = dict(zip(KEY_MENTAL_STATES, list(COLORS.values())[:len(KEY_MENTAL_STATES)]))
    if "about-task" in state_colors:
        state_colors["about-task"] = ABOUT_TASK_COLOR

    fig, axes = plt.subplots(2, 3, figsize=(10, 6))
    axes_flat = axes.flatten()

    for i, state in enumerate(KEY_MENTAL_STATES):
        ax = axes_flat[i]
        color = state_colors[state]
        sub = props[props["probe_response"] == state].copy()

        summary = (
            sub.groupby([TREATMENT_VAR, "modality"])["proportion"]
            .agg(["mean", "sem"])
            .reset_index()
        )

        # Connect Placebo -> MPH within the same modality
        for mod in ["Auditory", "Visual"]:
            mod_rows = summary[summary["modality"] == mod].set_index(TREATMENT_VAR)
            if {"Placebo", "Methylphenidate"}.issubset(mod_rows.index):
                xs = [treatment_x[t] + modality_dx[mod] for t in ["Placebo", "Methylphenidate"]]
                ys = [mod_rows.loc[t, "mean"] for t in ["Placebo", "Methylphenidate"]]
                ax.plot(xs, ys, ":", color=color, lw=1.6, alpha=0.8, zorder=1)

        for _, row in summary.iterrows():
            trt, mod = row[TREATMENT_VAR], row["modality"]
            if trt not in treatment_x:
                continue
            x = treatment_x[trt] + modality_dx[mod]
            is_mph = trt == "Methylphenidate"
            ax.errorbar(
                x, row["mean"], yerr=1.96 * row["sem"],
                fmt=modality_marker.get(mod, "o"),
                mfc=color if is_mph else "white",
                mec=color, color=color,
                ms=8, mew=1.4, lw=1.6, capsize=4, capthick=1.6, zorder=2,
            )

        ax.set_title(state_labels.get(state, state), fontsize=11, fontweight="bold", color=color)
        ax.set_xticks([treatment_x["Placebo"], treatment_x["Methylphenidate"]])
        ax.set_xticklabels(["Placebo", "MPH"], fontsize=9)
        ax.set_xlim(-0.35, 1.35)
        ax.set_ylabel("Mean proportion ± 95% CI", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)

    for j in range(len(KEY_MENTAL_STATES), 6):
        axes_flat[j].set_visible(False)

    ink = "#2B2B2B"
    handles = [
        plt.Line2D([], [], marker="o", mfc="white", mec=ink, color=ink, lw=0, ms=8, mew=1.4,
                   label="Placebo"),
        plt.Line2D([], [], marker="o", mfc=ink, mec=ink, color=ink, lw=0, ms=8, mew=1.4,
                   label="Methylphenidate"),
        plt.Line2D([], [], marker="o", mfc=ink, mec=ink, color=ink, lw=0, ms=8, mew=1.4,
                   label="Auditory"),
        plt.Line2D([], [], marker="s", mfc=ink, mec=ink, color=ink, lw=0, ms=8, mew=1.4,
                   label="Visual"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4,
               fontsize=9, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    return fig


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Run modality analysis pipeline."""
    print("=" * 80)
    print(f"{ANALYSIS_NAME.upper()}")
    print("=" * 80)
    
    # Create output directories
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(STATS_DIR, exist_ok=True)
    
    # Load and filter data
    df = load_data()
    n_initial = df["ID"].nunique()
    
    df, removal_reasons = filter_participants(df)
    n_final = df["ID"].nunique()
    n_removed = n_initial - n_final
    
    # Compute proportions by modality (for interaction)
    print("\nComputing proportions by treatment × modality...")
    props_full = compute_proportions_by_modality(df)
    props_full.to_csv(os.path.join(STATS_DIR, "proportions_by_modality.csv"), index=False)
    
    # Compute proportions by treatment only (collapsed modality)
    print("Computing proportions by treatment...")
    props_treatment = compute_proportions_by_treatment(df)
    props_treatment.to_csv(os.path.join(STATS_DIR, "proportions_by_treatment.csv"), index=False)
    
    # Compute proportions by modality only (collapsed treatment)
    print("Computing proportions by modality...")
    props_modality = compute_proportions_collapsed_modality(df)
    props_modality.to_csv(os.path.join(STATS_DIR, "proportions_collapsed_modality.csv"), index=False)
    
    # Compute modality effect
    print("Computing modality effects...")
    effects = compute_modality_effect(props_full)
    effects.to_csv(os.path.join(STATS_DIR, "modality_effects.csv"), index=False)
    
    # Descriptive statistics
    print("\nComputing descriptive statistics...")
    desc_stats = (
        props_full.groupby([TREATMENT_VAR, "modality", "probe_response"])["proportion"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    desc_stats.to_csv(os.path.join(STATS_DIR, "descriptive_stats.csv"), index=False)
    
    # Generate plots
    print("\nGenerating visualizations...")
    
    # Filter to key mental states
    plot_props_full = props_full[props_full["probe_response"].isin(KEY_MENTAL_STATES)].copy()
    plot_props_treatment = props_treatment[props_treatment["probe_response"].isin(KEY_MENTAL_STATES)].copy()
    plot_props_modality = props_modality[props_modality["probe_response"].isin(KEY_MENTAL_STATES)].copy()
    
    # 1. Treatment raincloud grid (simple effect)
    fig = create_treatment_raincloud_grid(plot_props_treatment, KEY_MENTAL_STATES)
    save_figure(fig, os.path.join(FIGURES_DIR, "raincloud_treatment"))
    plt.close(fig)
    print("  ✓ Treatment raincloud grid")
    
    # 2. Modality raincloud grid (simple effect)
    fig = create_modality_raincloud_grid(plot_props_modality, KEY_MENTAL_STATES)
    save_figure(fig, os.path.join(FIGURES_DIR, "raincloud_modality"))
    plt.close(fig)
    print("  ✓ Modality raincloud grid")
    
    # 3. Interaction raincloud grid (treatment × modality)
    fig = create_interaction_raincloud_grid(plot_props_full, KEY_MENTAL_STATES)
    save_figure(fig, os.path.join(FIGURES_DIR, "raincloud_interaction"))
    plt.close(fig)
    print("  ✓ Interaction raincloud grid")
    
    # 4. Modality effect by treatment
    fig = create_modality_effect_plot(effects)
    save_figure(fig, os.path.join(FIGURES_DIR, "modality_effect"))
    plt.close(fig)
    print("  ✓ Modality effect plot")
    
    # 5. Per-state dot plot: individual modality × treatment means with CI
    fig = create_modality_dots_per_state(plot_props_full)
    save_figure(fig, os.path.join(FIGURES_DIR, "modality_dots_per_state"))
    plt.close(fig)
    print("  ✓ Modality dots per state")
    
    # 6. Barplot + scatter alternatives (mental states on X)
    fig = create_barplot_scatter_plot(
        data=plot_props_treatment,
        x="probe_response",
        y="proportion",
        hue=TREATMENT_VAR,
        title="Treatment Effect on Mental States",
        ylabel="Proportion",
    )
    save_figure(fig, os.path.join(FIGURES_DIR, "barplot_scatter_bystate"))
    plt.close(fig)
    print("  ✓ Barplot + scatter (by mental state)")
    
    fig = create_boxplot_with_strip(
        data=plot_props_treatment,
        x="probe_response",
        y="proportion",
        hue=TREATMENT_VAR,
        title="Treatment Effect on Mental States",
        ylabel="Proportion",
    )
    save_figure(fig, os.path.join(FIGURES_DIR, "boxplot_strip_bystate"))
    plt.close(fig)
    print("  ✓ Boxplot + scatter (by mental state)")
    
    # 7. Barplot + scatter alternatives (treatment on X, mental states as hue)
    fig = create_barplot_scatter_by_treatment(
        data=plot_props_treatment,
        x=TREATMENT_VAR,
        y="proportion",
        hue="probe_response",
        title="Mental State Proportions by Treatment",
        ylabel="Proportion",
    )
    save_figure(fig, os.path.join(FIGURES_DIR, "barplot_scatter_bytreatment"))
    plt.close(fig)
    print("  ✓ Barplot + scatter (by treatment)")
    
    fig = create_boxplot_by_treatment(
        data=plot_props_treatment,
        x=TREATMENT_VAR,
        y="proportion",
        hue="probe_response",
        title="Mental State Proportions by Treatment",
        ylabel="Proportion",
    )
    save_figure(fig, os.path.join(FIGURES_DIR, "boxplot_bytreatment"))
    plt.close(fig)
    print("  ✓ Boxplot (by treatment)")

    # 6. Canonical stepped forest plot (if R results available)
    all_coefs_csv = os.path.join(STATS_DIR, "all_coefficients.csv")
    if os.path.exists(all_coefs_csv):
        # R script mislabels all non-intercept effects as "interaction";
        # reclassify from coefficient name using canonical GEE rules.
        coefs = normalize_gee_results(
            pd.read_csv(all_coefs_csv),
            reclassify_effect_type=True,
        )
        fig = create_stepped_forest_plot(
            coefs,
            f"{ANALYSIS_NAME}: Stepped Model Comparison",
            lrt_results=None,
            formula_strings=FORMULA_STRINGS,
        )
        if fig:
            save_figure(fig, os.path.join(FIGURES_DIR, "forest_modality_stepped"))
            plt.close(fig)
            print("  ✓ Forest plot (stepped)")

        # 7. NEW: Combined winning GEE plot
        # Use props_treatment which is collapsed across modality (the main treatment story)
        fig_comb = create_combined_winning_gee_plot(
            props=props_treatment,
            gee_df=coefs,
            lrt_df=None,  # Not currently exported in 08_modality_analysis.R
            treatment_var=TREATMENT_VAR,
            state_order=PROBE_RESPONSE_ORDER,
            reference="on-task",
        )
        if fig_comb:
            save_figure(fig_comb, os.path.join(FIGURES_DIR, "combined_gee_modality_winning"))
            plt.close(fig_comb)
            print("  ✓ Combined winning GEE plot")
    else:
        print("  ⚠ No R results found - run 08_modality_analysis.R first")
    
    # Generate report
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
            "modality_variable": MODALITY_VAR,
            "min_probe_responses": MIN_PROBE_RESPONSES,
            "key_mental_states": ", ".join(KEY_MENTAL_STATES),
            "hypothesis": "H1b: Modality-Specific Effects",
        }
    )
    
    print("\n" + "=" * 80)
    print(f"✓ {ANALYSIS_NAME.upper()} COMPLETE")
    print(f"  Outputs: {OUTPUT_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    main()
