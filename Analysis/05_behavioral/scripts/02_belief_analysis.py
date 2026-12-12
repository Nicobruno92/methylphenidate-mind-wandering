#!/usr/bin/env python3
"""
02 - Belief Analysis (Expectation/Placebo Effect)
================================================

Analyzes the effect of ACTUAL drug received (treatment) and whether the participant 
correctly guessed the drug (belief), as well as their interaction.

Includes:
    - Belief assessment visualization (contingency matrix)
    - Bang Index visualization
    - Expectation effect on mental states

Statistical companion: 02_belief_analysis.R (chi-square, Bang index, GEE)

Outputs:
    - Belief matrix heatmap
    - Raincloud plots: Mental state proportions by perceived treatment
    - Forest plots: Expectation effect estimates from GEE
    - Difference plots: Within-subject expectation effects
    - CSV: Descriptive statistics
"""

import os
import sys
from pathlib import Path
from typing import List, Optional

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils import (
    SUBJECTS, SESSIONS, TASKS, REPO_ROOT, RESULTS_FOLDER,
    BELIEF_OUTPUT_DIR, BELIEF_FIGURES_DIR, BELIEF_STATS_DIR, BELIEF_REPORT,
    PROBE_RESPONSE_ORDER, KEY_MENTAL_STATES, MENTAL_STATE_MAPPING,
    MIN_PROBE_RESPONSES, TREATMENT_PALETTE, HEATMAP_COLOR, DPI,
    load_unified_probe_data,
    create_raincloud_plot, save_figure,
    create_stepped_forest_plot,
    generate_subjective_probe_report,
    export_trial_level_data,
    normalize_gee_results, normalize_gee_model_comparison,
)
from utils.plotting import (
    create_barplot_scatter_plot, create_boxplot_with_strip,
    create_barplot_scatter_by_treatment, create_boxplot_by_treatment,
    create_combined_winning_gee_plot
)


# =============================================================================
# CONFIGURATION
# =============================================================================

OUTPUT_DIR = BELIEF_OUTPUT_DIR
FIGURES_DIR = BELIEF_FIGURES_DIR
STATS_DIR = BELIEF_STATS_DIR
REPORT_PATH = BELIEF_REPORT

ANALYSIS_NAME = "Expectation Effect Analysis"
TREATMENT_VAR = "belief"  # Perceived drug (what they thought they took)
PREDICTION_VAR = "correct_belief"  # whether they guessed correctly

# Correct Unblinding Palette
PREDICTION_PALETTE = ["#E63946", "#457B9D"]  # Red for Incorrect, Blue for Correct

# Formula strings shown in stepped forest plot panel titles
FORMULA_STRINGS = {
    "M0_treatment":   "P(state) ~ treatment",
    "M1_additive":    "P(state) ~ treatment + correct_belief",
    "M2_interaction": "P(state) ~ treatment × correct_belief",
}


# =============================================================================
# DATA LOADING
# =============================================================================

def load_data() -> pd.DataFrame:
    """
    Load unified probe data.

    Returns
    -------
    pd.DataFrame
        Behavioral data with treatment and unblinding columns.
    """
    print("Loading preprocessed unified probe data...")
    df = load_unified_probe_data()
    
    # Ensure prediction labels are readable
    if PREDICTION_VAR in df.columns:
        df[PREDICTION_VAR] = df[PREDICTION_VAR].astype(str).replace({
            'True': 'Correct', '1': 'Correct', '1.0': 'Correct', 'Correct': 'Correct',
            'False': 'Failed', '0': 'Failed', '0.0': 'Failed', 'Failed': 'Failed'
        })
        
    print(f"  Loaded {len(df)} observations, {df['ID'].nunique()} participants")
    return df


# =============================================================================
# ANALYSIS FUNCTIONS
# =============================================================================

def compute_proportions_by_interaction(df: pd.DataFrame) -> pd.DataFrame:
    """Compute proportions by treatment and prediction interaction."""
    # Group by interaction
    counts = (
        df.groupby(["ID", TREATMENT_VAR, PREDICTION_VAR, "probe_response"])
        .size()
        .reset_index(name="count")
    )
    
    totals = (
        counts.groupby(["ID", TREATMENT_VAR, PREDICTION_VAR])["count"]
        .sum()
        .reset_index(name="total")
    )
    
    props = counts.merge(totals, on=["ID", TREATMENT_VAR, PREDICTION_VAR])
    props["proportion"] = props["count"] / props["total"]
    
    return props

def compute_proportions_by_treatment(df: pd.DataFrame) -> pd.DataFrame:
    """Compute proportions by treatment (Placebo/MPH)."""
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

def load_gee_results() -> Optional[pd.DataFrame]:
    """Load GEE results from R companion script if available."""
    gee_file = os.path.join(STATS_DIR, "gee_expectation_effects.csv")
    if os.path.exists(gee_file):
        return pd.read_csv(gee_file)
    return None


def load_belief_assessment() -> Optional[pd.DataFrame]:
    """Load belief assessment results from R companion script."""
    assessment_file = os.path.join(STATS_DIR, "belief_assessment.csv")
    if os.path.exists(assessment_file):
        return pd.read_csv(assessment_file)
    return None


def compute_proportions_collapsed_prediction(df: pd.DataFrame) -> pd.DataFrame:
    """Compute proportions collapsed by prediction (Failed/Correct)."""
    counts = (
        df.groupby(["ID", PREDICTION_VAR, "probe_response"])
        .size()
        .reset_index(name="count")
    )
    
    totals = (
        counts.groupby(["ID", PREDICTION_VAR])["count"]
        .sum()
        .reset_index(name="total")
    )
    
    props = counts.merge(totals, on=["ID", PREDICTION_VAR])
    props["proportion"] = props["count"] / props["total"]
    
    return props

# =============================================================================
# VISUALIZATION
# =============================================================================



def create_treatment_raincloud_grid(
    props: pd.DataFrame,
    mental_states: List[str],
    ncols: int = 3
) -> plt.Figure:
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
    
    fig.suptitle(f'{ANALYSIS_NAME} - Mental State Proportions by Perceived Treatment', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout(pad=0.5)
    plt.subplots_adjust(left=0.05, right=0.98, top=0.98, bottom=0.05)
    return fig


def create_prediction_raincloud_grid(
    props: pd.DataFrame,
    mental_states: List[str],
    ncols: int = 3
) -> plt.Figure:
    import ptitprince as pt
    
    nrows = int(np.ceil(len(mental_states) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows))
    axes = axes.flatten() if len(mental_states) > 1 else [axes]
    
    for i, state in enumerate(mental_states):
        if i >= len(axes):
            break
        ax = axes[i]
        state_data = props[(props["probe_response"] == state) & (props[PREDICTION_VAR].isin(["Failed", "Correct"])) ].copy()
        
        if len(state_data) > 0:
            pt.RainCloud(
                x=PREDICTION_VAR,
                y="proportion",
                data=state_data,
                ax=ax,
                palette=PREDICTION_PALETTE,
                bw=0.2,
                width_viol=0.6,
                alpha=0.65,
                dodge=False,
                pointplot=True,
                move=0.2,
                order=["Failed", "Correct"]
            )
        ax.set_title(state.upper(), fontsize=11, fontweight='bold')
        ax.set_xlabel('')
        ax.set_ylabel('Proportion')
    
    for i in range(len(mental_states), len(axes)):
        axes[i].set_visible(False)
    
    fig.suptitle('Mental State Proportions by Correct Unblinding', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig


def create_interaction_raincloud_grid(
    props: pd.DataFrame,
    mental_states: List[str],
    ncols: int = 3
) -> plt.Figure:
    import ptitprince as pt
    
    nrows = int(np.ceil(len(mental_states) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3 * nrows))
    axes = axes.flatten() if len(mental_states) > 1 else [axes]
    
    for i, state in enumerate(mental_states):
        if i >= len(axes):
            break
        ax = axes[i]
        state_data = props[(props["probe_response"] == state) & (props[PREDICTION_VAR].isin(["Failed", "Correct"])) ].copy()
        
        if len(state_data) > 0:
            pt.RainCloud(
                x=TREATMENT_VAR,
                y="proportion",
                hue=PREDICTION_VAR,
                data=state_data,
                ax=ax,
                palette=PREDICTION_PALETTE,
                bw=0.2,
                width_viol=0.5,
                alpha=0.65,
                dodge=True,
                pointplot=True,
                move=0.2,
                hue_order=["Failed", "Correct"]
            )
            ax.legend(title="Unblinding", loc="upper right", fontsize=8)
        ax.set_title(state.upper(), fontsize=11, fontweight='bold')
        ax.set_xlabel('')
        ax.set_ylabel('Proportion')
    
    for i in range(len(mental_states), len(axes)):
        axes[i].set_visible(False)
    
    fig.suptitle('Expected Drug × Correct Unblinding Interaction', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig


def create_belief_matrix_combined(df: pd.DataFrame) -> plt.Figure:
    """
    Combined belief assessment figure with overall matrix and per-session breakdown.
    
    Creates a layout with:
    - Left panel (spanning full height): Overall belief matrix (all sessions combined)
    - Top-right panel: Session A confusion matrix
    - Bottom-right panel: Session B confusion matrix
    
    Uses NPG color palette with consistent PCB/MPH ordering for session panels
    and full drug names for the overall panel.
    
    Parameters
    ----------
    df : pd.DataFrame
        Unified probe data with columns: ID, session, treatment, belief.

    Returns
    -------
    plt.Figure
    """
    from matplotlib.colors import LinearSegmentedColormap
    import matplotlib.gridspec as gridspec

    # Continuous colormap: white → heatmap_color (set in config.yaml colors.heatmap_color)
    npg_cmap = LinearSegmentedColormap.from_list("heatmap_cmap", ["#FFFFFF", HEATMAP_COLOR])

    trt_order = ["Placebo", "Methylphenidate"]
    trt_labels_full = ["Placebo", "Methylphenidate"]
    trt_labels_short = ["PCB", "MPH"]

    unique = df[["ID", "session", "treatment", "belief"]].drop_duplicates()

    # Load or compute overall contingency
    contingency_csv = os.path.join(STATS_DIR, "contingency_table_overall.csv")
    if os.path.exists(contingency_csv):
        contingency = pd.read_csv(contingency_csv, index_col=0)
        contingency = contingency.reindex(index=trt_order, columns=trt_order)
        total = contingency.values.sum()
        correct = (
            contingency.loc["Placebo", "Placebo"]
            + contingency.loc["Methylphenidate", "Methylphenidate"]
        )
    else:
        session_data = df.drop_duplicates(subset=["ID", "session"])
        session_data = session_data[
            session_data["treatment"].notna() & session_data["belief"].notna()
        ]
        contingency = pd.crosstab(session_data["treatment"], session_data["belief"])
        contingency = (
            contingency.reindex(index=trt_order, columns=trt_order).fillna(0).astype(int)
        )
        correct = (session_data["treatment"] == session_data["belief"]).sum()
        total = len(session_data)

    # GridSpec: large overall panel on the left (spanning 2 rows),
    # two compact session panels stacked on the right
    fig = plt.figure(figsize=(10, 5.5))
    gs = gridspec.GridSpec(
        2, 2,
        width_ratios=[1.6, 1],
        hspace=0.45,
        wspace=0.35,
        figure=fig,
    )
    ax_overall = fig.add_subplot(gs[:, 0])
    ax_ses_a = fig.add_subplot(gs[0, 1])
    ax_ses_b = fig.add_subplot(gs[1, 1])

    # --- Overall panel (left, full height) ---
    row_pct_overall = contingency.div(contingency.sum(axis=1), axis=0) * 100
    row_pct_overall_clean = row_pct_overall.fillna(0)
    annot_overall = (
        contingency.astype(str)
        + "\n(" + row_pct_overall_clean.round(0).astype(int).astype(str) + "%)"
    )
    sns.heatmap(
        row_pct_overall,
        annot=annot_overall,
        fmt="",
        cmap=npg_cmap,
        ax=ax_overall,
        cbar=False,
        linewidths=0.5,
        linecolor="white",
        annot_kws={"size": 18, "fontweight": "bold"},
        vmin=0,
        vmax=100,
    )
    ax_overall.set_xlabel("Belief Drug", fontsize=12, fontweight="bold")
    ax_overall.set_ylabel("Actual Drug", fontsize=12, fontweight="bold")
    ax_overall.set_xticklabels(trt_labels_full, fontsize=11)
    ax_overall.set_yticklabels(trt_labels_full, fontsize=11, rotation=0)

    # --- Session panels (right column, stacked) ---
    for ax, ses, label, add_xlabel in [
        (ax_ses_a, "a", "Session A", False),
        (ax_ses_b, "b", "Session B", True),
    ]:
        sub = unique[unique["session"] == ses]
        ct = pd.crosstab(sub["treatment"], sub["belief"])
        for trt in trt_order:
            if trt not in ct.index:
                ct.loc[trt] = 0
            if trt not in ct.columns:
                ct[trt] = 0
        ct = ct.loc[trt_order, trt_order]

        row_pct = ct.div(ct.sum(axis=1), axis=0) * 100
        # fillna(0) prevents NaN for zero-count rows (e.g. MPH row absent in session)
        row_pct_clean = row_pct.fillna(0)
        annot = ct.astype(str) + "\n(" + row_pct_clean.round(0).astype(int).astype(str) + "%)"

        sns.heatmap(
            row_pct,
            annot=annot,
            fmt="",
            cmap=npg_cmap,
            linewidths=0.5,
            ax=ax,
            cbar=False,
            linecolor="white",
            annot_kws={"size": 12},
            vmin=0,
            vmax=100,
        )
        ax.set_title(label, fontsize=13, fontweight="bold")
        ax.set_xlabel("Belief Drug" if add_xlabel else "", fontsize=11,
                      fontweight="bold" if add_xlabel else "normal")
        ax.set_ylabel("")
        ax.set_xticklabels(trt_labels_short, fontsize=10)
        ax.set_yticklabels(trt_labels_short, fontsize=10, rotation=0)

    plt.tight_layout()
    return fig




# =============================================================================
# MAIN
# =============================================================================

def main():
    """Run belief analysis pipeline."""
    print("=" * 80)
    print(f"{ANALYSIS_NAME.upper()}")
    print("=" * 80)
    
    # Create output directories
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(STATS_DIR, exist_ok=True)
    
    # Load unified data
    df = load_data()

    if PREDICTION_VAR not in df.columns or df[PREDICTION_VAR].isna().all():
        print("  ⚠ No blinding/unblinding interaction data available")
        return
    
    print("\nComputing proportions by treatment × prediction...")
    props_full = compute_proportions_by_interaction(df)
    props_full.to_csv(os.path.join(STATS_DIR, "proportions_by_interaction.csv"), index=False)
    
    print("Computing proportions by actual treatment...")
    props_treatment = compute_proportions_by_treatment(df)
    props_treatment.to_csv(os.path.join(STATS_DIR, "proportions_by_treatment.csv"), index=False)
    
    print("Computing proportions by correct prediction...")
    props_prediction = compute_proportions_collapsed_prediction(df)
    props_prediction.to_csv(os.path.join(STATS_DIR, "proportions_collapsed_prediction.csv"), index=False)
    

    
    print("\nComputing descriptive statistics...")
    desc_stats = (
        props_full.groupby([TREATMENT_VAR, PREDICTION_VAR, "probe_response"])["proportion"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    desc_stats.to_csv(os.path.join(STATS_DIR, "descriptive_stats.csv"), index=False)
    
    print("\nGenerating visualizations...")
    
    plot_props_full = props_full[props_full["probe_response"].isin(KEY_MENTAL_STATES)].copy()
    plot_props_treatment = props_treatment[props_treatment["probe_response"].isin(KEY_MENTAL_STATES)].copy()
    plot_props_prediction = props_prediction[props_prediction["probe_response"].isin(KEY_MENTAL_STATES)].copy()
    
    # 0. Combined belief assessment figure (overall + per-session)
    fig = create_belief_matrix_combined(df)
    save_figure(fig, os.path.join(FIGURES_DIR, "belief_matrix_combined"))
    plt.close(fig)
    print("  ✓ Combined belief assessment matrix")
    
    # 1. Treatment raincloud grid (simple effect)
    fig = create_treatment_raincloud_grid(plot_props_treatment, KEY_MENTAL_STATES)
    save_figure(fig, os.path.join(FIGURES_DIR, "raincloud_treatment"))
    plt.close(fig)
    print("  ✓ Actual drug raincloud grid")
    
    # 2. Prediction raincloud grid (simple effect)
    fig = create_prediction_raincloud_grid(plot_props_prediction, KEY_MENTAL_STATES)
    save_figure(fig, os.path.join(FIGURES_DIR, "raincloud_prediction"))
    plt.close(fig)
    print("  ✓ Correct prediction raincloud grid")
    
    # 3. Interaction raincloud grid (treatment × prediction)
    fig = create_interaction_raincloud_grid(plot_props_full, KEY_MENTAL_STATES)
    save_figure(fig, os.path.join(FIGURES_DIR, "raincloud_interaction"))
    plt.close(fig)
    print("  ✓ Interaction raincloud grid")
    
    # 4. Barplot + scatter alternatives (mental states on X)
    fig = create_barplot_scatter_plot(
        data=plot_props_treatment,
        x="probe_response",
        y="proportion",
        hue=TREATMENT_VAR,
        title="Belief Effect on Mental States",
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
        title="Belief Effect on Mental States",
        ylabel="Proportion",
    )
    save_figure(fig, os.path.join(FIGURES_DIR, "boxplot_strip_bystate"))
    plt.close(fig)
    print("  ✓ Boxplot + scatter (by mental state)")
    
    # 5. Barplot + scatter alternatives (treatment on X, mental states as hue)
    fig = create_barplot_scatter_by_treatment(
        data=plot_props_treatment,
        x=TREATMENT_VAR,
        y="proportion",
        hue="probe_response",
        title="Mental State Proportions by Belief",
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
        title="Mental State Proportions by Belief",
        ylabel="Proportion",
    )
    save_figure(fig, os.path.join(FIGURES_DIR, "boxplot_bytreatment"))
    plt.close(fig)
    print("  ✓ Boxplot (by treatment)")
    
    # 6. Forest plots from R results (if available)
    all_coefs_csv = os.path.join(STATS_DIR, "all_coefficients.csv")
    model_comparison_csv = os.path.join(STATS_DIR, "model_comparison.csv")
    if os.path.exists(all_coefs_csv):
        coefs = normalize_gee_results(
            pd.read_csv(all_coefs_csv), reclassify_effect_type=True
        )
        lrt = (
            normalize_gee_model_comparison(pd.read_csv(model_comparison_csv))
            if os.path.exists(model_comparison_csv) else None
        )
        fig = create_stepped_forest_plot(
            coefs,
            f"{ANALYSIS_NAME}: Treatment × Correct Belief",
            lrt_results=lrt,
            formula_strings=FORMULA_STRINGS,
        )
        if fig:
            save_figure(fig, os.path.join(FIGURES_DIR, "forest_belief_stepped"))
            plt.close(fig)
            print("  ✓ Forest plot (stepped)")

        # 7. NEW: Combined winning GEE plot (Dumbbell + Forest + Proportions)
        # Use props_treatment which compares Thought PCB vs Thought MPH
        fig = create_combined_winning_gee_plot(
            props=props_treatment,
            gee_df=coefs,
            lrt_df=lrt,
            treatment_var=TREATMENT_VAR,
            state_order=PROBE_RESPONSE_ORDER,
            reference="on-task"
        )
        if fig:
            save_figure(fig, os.path.join(FIGURES_DIR, "combined_gee_belief_winning"))
            plt.close(fig)
            print("  ✓ Combined winning GEE plot")
    else:
        print("  ⚠ No GEE results found - run 02_belief_analysis.R first")
    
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
            "prediction_variable": PREDICTION_VAR,
            "min_probe_responses": MIN_PROBE_RESPONSES,
            "key_mental_states": ", ".join(KEY_MENTAL_STATES),
            "hypothesis": "Interaction Effect",
        }
    )
    
    print("\n" + "=" * 80)
    print(f"✓ {ANALYSIS_NAME.upper()} COMPLETE")
    print(f"  Outputs: {OUTPUT_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    main()
