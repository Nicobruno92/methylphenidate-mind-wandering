#!/usr/bin/env python3
"""
01 - Treatment Analysis (Pharmacological Effect)
================================================

Analyzes the effect of ACTUAL drug received (treatment variable)
on mental state proportions. This captures the true pharmacological effect.

Statistical companion: 01_treatment_analysis.R (multinomial GEE)
"""

import os
import sys
from pathlib import Path
from typing import List, Optional

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils import (
    SUBJECTS, SESSIONS, TASKS, REPO_ROOT, RESULTS_FOLDER,
    TREATMENT_OUTPUT_DIR, TREATMENT_FIGURES_DIR, TREATMENT_STATS_DIR, TREATMENT_REPORT,
    PROBE_RESPONSE_ORDER, KEY_MENTAL_STATES,
    MIN_PROBE_RESPONSES, TREATMENT_PALETTE, DPI,
    load_unified_probe_data,
    create_raincloud_plot, create_forest_plot_from_gee, save_figure,
    create_spaghetti_grid,
    generate_subjective_probe_report,
    compute_proportions_by_treatment,
)
from utils.plotting import (
    create_barplot_scatter_plot, create_boxplot_with_strip,
    create_barplot_scatter_by_treatment, create_boxplot_by_treatment,
    create_combined_gee_plot,
)


# =============================================================================
# CONFIGURATION
# =============================================================================

OUTPUT_DIR = TREATMENT_OUTPUT_DIR
FIGURES_DIR = TREATMENT_FIGURES_DIR
STATS_DIR = TREATMENT_STATS_DIR
REPORT_PATH = TREATMENT_REPORT

ANALYSIS_NAME = "Pharmacological Effect Analysis"
TREATMENT_VAR = "treatment"  # Actual drug received


# =============================================================================
# DATA LOADING
# =============================================================================

def load_data() -> pd.DataFrame:
    """
    Load unified probe-level data.

    Returns
    -------
    pd.DataFrame
        Behavioral data with treatment columns.
    """
    print("Loading preprocessed unified probe data...")
    df = load_unified_probe_data()
    print(f"  Loaded {len(df)} observations, {df['ID'].nunique()} participants")
    return df


# =============================================================================
# ANALYSIS FUNCTIONS
# =============================================================================

def compute_proportions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute mental state proportions per subject and treatment.

    Uses shared utility function for consistent computation across scripts.

    Parameters
    ----------
    df : pd.DataFrame
        Behavioral data with probe responses.

    Returns
    -------
    pd.DataFrame
        Proportions by ID, treatment, and probe_response.
    """
    return compute_proportions_by_treatment(df, treatment_var=TREATMENT_VAR)


def compute_treatment_effect(props: pd.DataFrame) -> pd.DataFrame:
    """Compute within-subject treatment effect (MTH - PCB)."""
    pivot = props.pivot_table(
        index=["ID", "probe_response"],
        columns=TREATMENT_VAR,
        values="proportion",
        fill_value=0
    ).reset_index()
    
    if "Methylphenidate" in pivot.columns and "Placebo" in pivot.columns:
        pivot["treatment_effect"] = pivot["Methylphenidate"] - pivot["Placebo"]
    
    return pivot


def load_gee_results() -> Optional[pd.DataFrame]:
    """Load GEE results from R companion script if available."""
    gee_file = os.path.join(STATS_DIR, "gee_treatment_effects.csv")
    if os.path.exists(gee_file):
        return pd.read_csv(gee_file)
    return None


# =============================================================================
# VISUALIZATION
# =============================================================================

def create_raincloud_grid(
    props: pd.DataFrame,
    mental_states: List[str],
    ncols: int = 3
) -> plt.Figure:
    """Create grid of raincloud plots for each mental state."""
    nrows = int(np.ceil(len(mental_states) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows))
    axes = axes.flatten() if len(mental_states) > 1 else [axes]
    
    for i, state in enumerate(mental_states):
        ax = axes[i]
        state_data = props[props["probe_response"] == state].copy()
        
        if len(state_data) > 0:
            import ptitprince as pt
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
    
    fig.suptitle(f'{ANALYSIS_NAME} - Mental State Proportions by Perceived Treatment', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig


def create_treatment_effect_plot(effect_df: pd.DataFrame) -> plt.Figure:
    """Create violin plot showing within-subject treatment effects."""
    import seaborn as sns
    
    plot_df = effect_df[effect_df["probe_response"].isin(PROBE_RESPONSE_ORDER)].copy()
    plot_df["probe_response"] = pd.Categorical(
        plot_df["probe_response"], 
        categories=PROBE_RESPONSE_ORDER, 
        ordered=True
    )
    plot_df = plot_df.sort_values("probe_response")
    
    fig, ax = plt.subplots(figsize=(6, 3))
    
    sns.violinplot(
        data=plot_df, x="probe_response", y="treatment_effect",
        color="#2E86AB", alpha=0.3, inner=None, ax=ax
    )
    sns.stripplot(
        data=plot_df, x="probe_response", y="treatment_effect",
        color="#2E86AB", alpha=0.6, jitter=0.1, ax=ax
    )
    
    # Add mean markers
    for i, state in enumerate(PROBE_RESPONSE_ORDER):
        state_vals = plot_df[plot_df["probe_response"] == state]["treatment_effect"]
        if len(state_vals) > 0:
            ax.plot(i, state_vals.mean(), 'o', color='black', markersize=10, zorder=10)
    
    ax.axhline(0, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
    ax.set_xlabel("Mental State", fontsize=12, fontweight='bold')
    ax.set_ylabel("Treatment Effect\n(MTH - PCB)", fontsize=12, fontweight='bold')
    ax.set_title(f"{ANALYSIS_NAME} - Within-Subject Treatment Effect", fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    return fig


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Run treatment analysis pipeline."""
    print("=" * 80)
    print(f"{ANALYSIS_NAME.upper()}")
    print("=" * 80)
    
    # Create output directories
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(STATS_DIR, exist_ok=True)
    
    # Load data (already filtered by 00_prepare_dataset)
    df = load_data()
    
    # Compute proportions
    print("\nComputing mental state proportions...")
    props = compute_proportions(df)
    props.to_csv(os.path.join(STATS_DIR, "proportions.csv"), index=False)
    
    # Compute treatment effects
    print("Computing treatment effects...")
    effects = compute_treatment_effect(props)
    effects.to_csv(os.path.join(STATS_DIR, "treatment_effects.csv"), index=False)
    
    # Generate plots
    print("\nGenerating visualizations...")
    
    # Ensure correct order for all plots
    plot_props = props[props["probe_response"].isin(PROBE_RESPONSE_ORDER)].copy()
    plot_props["probe_response"] = pd.Categorical(
        plot_props["probe_response"],
        categories=PROBE_RESPONSE_ORDER,
        ordered=True
    )
    
    # Get significance from GEE results for raincloud plots
    from utils import get_significance_from_gee
    gee_csv = os.path.join(STATS_DIR, "gee_treatment_effects.csv")
    significance = get_significance_from_gee(gee_csv, use_corrected=True)
    
    # 1. Main raincloud plot with significance markers
    fig, ax = create_raincloud_plot(
        data=plot_props,
        x="probe_response",
        y="proportion",
        hue=TREATMENT_VAR,
        title=f"{ANALYSIS_NAME} - Treatment Effect on Mental States",
        ylabel="Proportion",
        save_path=os.path.join(FIGURES_DIR, "raincloud_main"),
        significance=significance,
    )
    plt.close(fig)
    print("  ✓ Main raincloud plot (with significance)")
    
    # 1b. Barplot + scatter alternative
    fig = create_barplot_scatter_plot(
        data=plot_props,
        x="probe_response",
        y="proportion",
        hue=TREATMENT_VAR,
        title=f"{ANALYSIS_NAME} - Treatment Effect on Mental States",
        ylabel="Proportion",
        significance=significance,
    )
    save_figure(fig, os.path.join(FIGURES_DIR, "barplot_scatter_main"))
    plt.close(fig)
    print("  ✓ Barplot + scatter plot (alternative)")
    
    # 1c. Boxplot alternative
    fig = create_boxplot_with_strip(
        data=plot_props,
        x="probe_response",
        y="proportion",
        hue=TREATMENT_VAR,
        title=f"{ANALYSIS_NAME} - Treatment Effect on Mental States",
        ylabel="Proportion",
        significance=significance,
    )
    save_figure(fig, os.path.join(FIGURES_DIR, "boxplot_strip_main"))
    plt.close(fig)
    print("  ✓ Boxplot + scatter plot (alternative)")
    
    # 2. Grid of raincloud plots
    fig = create_raincloud_grid(plot_props, PROBE_RESPONSE_ORDER)
    save_figure(fig, os.path.join(FIGURES_DIR, "raincloud_grid"))
    plt.close(fig)
    print("  ✓ Raincloud grid")
    
    # 3. Treatment effect plot
    fig = create_treatment_effect_plot(effects)
    save_figure(fig, os.path.join(FIGURES_DIR, "treatment_effect"))
    plt.close(fig)
    print("  ✓ Treatment effect plot")

    # 4. Per-subject paired spaghetti
    fig = create_spaghetti_grid(
        plot_props, y_col="proportion",
        ylabel="Proportion",
        title="Mental-state proportions: Placebo → MPH (per subject)",
    )
    save_figure(fig, os.path.join(FIGURES_DIR, "spaghetti_treatment"))
    plt.close(fig)
    print("  ✓ Per-subject spaghetti")
    
    # 4. Forest plot from GEE results (if available)
    gee_results = load_gee_results()
    if gee_results is not None:
        create_forest_plot_from_gee(
            gee_results,
            save_path=os.path.join(FIGURES_DIR, "forest_treatment_effects.png"),
            title=f"{ANALYSIS_NAME} - GEE Treatment Effects"
        )
        print("  ✓ Forest plot (GEE)")
        
        # 4b. Combined GEE story plot
        fig = create_combined_gee_plot(
            props=plot_props,
            gee_df=gee_results,
            treatment_var=TREATMENT_VAR,
            state_order=PROBE_RESPONSE_ORDER,
            reference="on-task"
        )
        save_figure(fig, os.path.join(FIGURES_DIR, "combined_gee_treatment"))
        plt.close(fig)
        print("  ✓ Combined GEE plot")
    else:
        print("  ⚠ No GEE results found - run 01_treatment_analysis.R first")
    
    # 5. Barplot + scatter alternatives (treatment on X, mental states as hue)
    fig = create_barplot_scatter_by_treatment(
        data=plot_props,
        x=TREATMENT_VAR,
        y="proportion",
        hue="probe_response",
        title=f"{ANALYSIS_NAME} - Mental State Proportions by Treatment",
        ylabel="Proportion",
        key_mental_states=PROBE_RESPONSE_ORDER,
    )
    save_figure(fig, os.path.join(FIGURES_DIR, "barplot_scatter_bytreatment"))
    plt.close(fig)
    print("  ✓ Barplot + scatter (by treatment)")
    
    fig = create_boxplot_by_treatment(
        data=plot_props,
        x=TREATMENT_VAR,
        y="proportion",
        hue="probe_response",
        title=f"{ANALYSIS_NAME} - Mental State Proportions by Treatment",
        ylabel="Proportion",
        key_mental_states=PROBE_RESPONSE_ORDER,
    )
    save_figure(fig, os.path.join(FIGURES_DIR, "boxplot_bytreatment"))
    plt.close(fig)
    print("  ✓ Boxplot (by treatment)")
    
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
            "min_probe_responses": MIN_PROBE_RESPONSES,
            "key_mental_states": ", ".join(KEY_MENTAL_STATES),
        }
    )
    
    print("\n" + "=" * 80)
    print(f"✓ {ANALYSIS_NAME.upper()} COMPLETE")
    print(f"  Outputs: {OUTPUT_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    main()
