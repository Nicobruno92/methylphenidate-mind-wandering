#!/usr/bin/env python3
"""
03 - Depth/Immersion Analysis
=============================

Analyzes treatment effects on immersion (depth) reports.

Preregistered Hypotheses:
    H2:  depth ~ treatment + (1|participant)
         Tests if methylphenidate increases immersion reports vs placebo
    H2a: depth ~ treatment × mental_state + (1|participant)
         Tests if mental state moderates the treatment effect on immersion

Statistical companion: 03_depth_analysis.R (ordinal mixed models)

Outputs:
    - Raincloud plots: Depth scores by treatment and mental state
    - Forest plots: Treatment effects on immersion (H2, H2a)
    - CSV: Descriptive statistics, model results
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
    DEPTH_OUTPUT_DIR, DEPTH_FIGURES_DIR, DEPTH_STATS_DIR, DEPTH_REPORT,
    PROBE_RESPONSE_ORDER, KEY_MENTAL_STATES, DEPTH_MAP,
    MIN_PROBE_RESPONSES, TREATMENT_PALETTE, DEPTH_PALETTE, COLORS,
    load_unified_probe_data,
    save_figure, create_stepped_forest_plot, create_spaghetti_grid,
    create_combined_horizontal_lmm_plot,
    generate_subjective_probe_report,
    normalize_gee_results, normalize_gee_model_comparison,
    # Shared preprocessing functions
    compute_proportions_by_moderator,
)
from utils.plotting import (
    create_barplot_scatter_plot, create_boxplot_with_strip,
    create_barplot_scatter_by_treatment, create_boxplot_by_treatment,
    ABOUT_TASK_COLOR,
)
from utils.moderator_plots import (
    create_boxplot_by_moderator, create_treatment_by_moderator_boxplot,
    create_simple_boxplot_comparison, create_simple_boxplot_paired,
    create_simple_interaction_boxplot
)


# =============================================================================
# CONFIGURATION
# =============================================================================

OUTPUT_DIR = DEPTH_OUTPUT_DIR
FIGURES_DIR = DEPTH_FIGURES_DIR
STATS_DIR = DEPTH_STATS_DIR
REPORT_PATH = DEPTH_REPORT

ANALYSIS_NAME = "Depth/Immersion Analysis"
TREATMENT_VAR = "treatment"  # Actual drug received
DEPTH_VAR = "depth_category"

# Mental state colors from NPG palette
STATE_COLORS = {
    "on-task": COLORS["npg_4"],      # Navy blue
    "about-task": ABOUT_TASK_COLOR,  # Pastel violet — avoid collision with MPH turquoise
    "distracted": COLORS["npg_1"],   # Red/coral
    "deliberate": COLORS["npg_3"],   # Teal green
    "spontaneous": COLORS["npg_5"],  # Light salmon
    "blank": COLORS["npg_6"],        # Blue lavender
}

# Formula strings shown in stepped forest plot panel titles
FORMULA_STRINGS = {
    "M0_treatment":  "depth ~ treatment",
    "M1_additive":   "depth ~ treatment + mental_state",
    "M2_interaction": "depth ~ treatment × mental_state",
}


# =============================================================================
# DATA LOADING
# =============================================================================

def load_data() -> pd.DataFrame:
    """
    Load unified probe data and apply depth mapping.

    Returns
    -------
    pd.DataFrame
        Behavioral data with treatment and depth columns.
    """
    print("Loading preprocessed unified probe data...")
    df = load_unified_probe_data()
    
    # Create depth category from depth_key
    if "depth_key" in df.columns:
        df[DEPTH_VAR] = df["depth_key"].map(DEPTH_MAP)
    
    print(f"  Loaded {len(df)} probe observations, {df['ID'].nunique()} participants")
    return df


# =============================================================================
# ANALYSIS FUNCTIONS
# =============================================================================

def compute_proportions_by_depth(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute mental state proportions per subject, treatment, and depth.

    Uses shared utility function for consistent computation across scripts.

    Parameters
    ----------
    df : pd.DataFrame
        Behavioral data with probe responses and depth category.

    Returns
    -------
    pd.DataFrame
        Proportions by ID, treatment, depth, and probe_response.
    """
    return compute_proportions_by_moderator(
        df, moderator_var=DEPTH_VAR, treatment_var=TREATMENT_VAR
    )


def compute_proportions_by_depth_legacy(df: pd.DataFrame) -> pd.DataFrame:
    """Legacy implementation - kept for reference."""
    probe_trials = df[
        (df["distance_to_segment_end"] == 0) & 
        (df[DEPTH_VAR].notna())
    ].copy()
    
    counts = (
        probe_trials.groupby(["ID", TREATMENT_VAR, DEPTH_VAR, "probe_response"])
        .size()
        .reset_index(name="count")
    )
    
    totals = (
        counts.groupby(["ID", TREATMENT_VAR, DEPTH_VAR])["count"]
        .sum()
        .reset_index(name="total")
    )
    
    props = counts.merge(totals, on=["ID", TREATMENT_VAR, DEPTH_VAR])
    props["proportion"] = props["count"] / props["total"]
    
    return props


def compute_depth_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Compute mean depth scores per subject, treatment, and mental state."""
    probe_trials = df[
        (df["distance_to_segment_end"] == 0) & 
        (df["depth_key"].notna())
    ].copy()
    
    depth_means = (
        probe_trials.groupby(["ID", TREATMENT_VAR, "probe_response"])["depth_key"]
        .mean()
        .reset_index(name="mean_depth")
    )
    
    return depth_means


def compute_treatment_effect_by_depth(props: pd.DataFrame) -> pd.DataFrame:
    """Compute treatment effect (MTH - PCB) separately for each depth level."""
    pivot = props.pivot_table(
        index=["ID", "probe_response", DEPTH_VAR],
        columns=TREATMENT_VAR,
        values="proportion",
        fill_value=0
    ).reset_index()
    
    if "Methylphenidate" in pivot.columns and "Placebo" in pivot.columns:
        pivot["treatment_effect"] = pivot["Methylphenidate"] - pivot["Placebo"]
    
    return pivot


def load_gee_results() -> Optional[pd.DataFrame]:
    """Load GEE results from R companion script if available."""
    gee_file = os.path.join(STATS_DIR, "gee_depth_interaction.csv")
    if os.path.exists(gee_file):
        return pd.read_csv(gee_file)
    return None


# =============================================================================
# VISUALIZATION
# =============================================================================

def create_depth_by_mental_state_grid(
    props: pd.DataFrame,
    mental_states: List[str],
    ncols: int = 3
) -> plt.Figure:
    """Create 2x3 grid showing depth × treatment for each mental state."""
    import ptitprince as pt
    
    nrows = int(np.ceil(len(mental_states) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows))
    axes = axes.flatten()
    
    # Filter to high depth only for this visualization
    high_depth = props[props[DEPTH_VAR] == "high"].copy()
    
    for i, state in enumerate(mental_states):
        if i >= len(axes):
            break
        ax = axes[i]
        state_data = high_depth[high_depth["probe_response"] == state].copy()
        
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
        ax.set_ylabel('Proportion (High Depth)')
    
    for i in range(len(mental_states), len(axes)):
        axes[i].set_visible(False)
    
    fig.suptitle('Depth × Treatment Interaction - High Depth Proportions', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout(pad=0.5)
    plt.subplots_adjust(left=0.05, right=0.98, top=0.98, bottom=0.05)
    return fig


def create_treatment_effect_by_depth_plot(effect_df: pd.DataFrame) -> plt.Figure:
    """Create violin plot comparing treatment effects for low vs high depth."""
    plot_df = effect_df[effect_df["probe_response"].isin(PROBE_RESPONSE_ORDER)].copy()
    plot_df["probe_response"] = pd.Categorical(
        plot_df["probe_response"], 
        categories=PROBE_RESPONSE_ORDER, 
        ordered=True
    )
    plot_df = plot_df.sort_values("probe_response")
    
    fig, ax = plt.subplots(figsize=(8, 4))
    
    sns.violinplot(
        data=plot_df, x="probe_response", y="treatment_effect",
        hue=DEPTH_VAR, hue_order=["low", "high"],
        palette=DEPTH_PALETTE, alpha=0.3, inner=None, ax=ax, split=True
    )
    
    ax.axhline(0, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
    ax.set_xlabel("Mental State", fontsize=12, fontweight='bold')
    ax.set_ylabel("Treatment Effect\n(Methylphenidate - Placebo)", fontsize=12, fontweight='bold')
    ax.set_title("Treatment Effect by Depth of Engagement", fontsize=14, fontweight='bold')
    ax.legend(title="Depth", loc="upper right")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    return fig


def create_depth_scores_plot(depth_df: pd.DataFrame) -> plt.Figure:
    """Create grid showing mean depth scores by mental state and treatment."""
    import ptitprince as pt
    
    plot_df = depth_df[depth_df["probe_response"].isin(KEY_MENTAL_STATES)].copy()
    
    ncols = 3
    nrows = int(np.ceil(len(KEY_MENTAL_STATES) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows))
    axes = axes.flatten()
    
    for i, state in enumerate(KEY_MENTAL_STATES):
        if i >= len(axes):
            break
        ax = axes[i]
        state_data = plot_df[plot_df["probe_response"] == state].copy()
        
        if len(state_data) > 0:
            pt.RainCloud(
                x=TREATMENT_VAR,
                y="mean_depth",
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
        ax.set_ylabel('Mean Depth Score')
    
    for i in range(len(KEY_MENTAL_STATES), len(axes)):
        axes[i].set_visible(False)
    
    fig.suptitle('Depth Scores by Mental State and Treatment', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Run depth interaction analysis pipeline."""
    print("=" * 80)
    print(f"{ANALYSIS_NAME.upper()}")
    print("=" * 80)
    
    # Create output directories
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(STATS_DIR, exist_ok=True)
    
    # Load unified data
    df = load_data()

    # Check if depth data exists
    if DEPTH_VAR not in df.columns or df[DEPTH_VAR].isna().all():
        print("  ⚠ No depth data available - skipping analysis")
        return
    
    # Compute proportions by depth
    print("\nComputing proportions by depth...")
    props = compute_proportions_by_depth(df)
    props.to_csv(os.path.join(STATS_DIR, "proportions_by_depth.csv"), index=False)
    
    # Compute depth scores
    print("Computing depth scores...")
    depth_scores = compute_depth_scores(df)
    depth_scores.to_csv(os.path.join(STATS_DIR, "depth_scores.csv"), index=False)
    
    # Compute treatment effects by depth
    print("Computing treatment effects by depth...")
    effects = compute_treatment_effect_by_depth(props)
    effects.to_csv(os.path.join(STATS_DIR, "treatment_effects_by_depth.csv"), index=False)
    
    # Generate plots
    print("\nGenerating visualizations...")
    
    # 1. Depth × mental state grid
    plot_props = props[props["probe_response"].isin(KEY_MENTAL_STATES)].copy()
    fig = create_depth_by_mental_state_grid(plot_props, KEY_MENTAL_STATES)
    save_figure(fig, os.path.join(FIGURES_DIR, "depth_by_mental_state"))
    plt.close(fig)
    print("  ✓ Depth × mental state grid")
    
    # 1b. NEW: Depth level comparison (the relevant moderator contrast)
    # Compare Low vs High Depth directly (across all treatments)
    # Build palette dict from unique DEPTH_MAP values
    depth_categories = sorted(set(DEPTH_MAP.values()))
    depth_palette_dict = {cat: DEPTH_PALETTE[i] for i, cat in enumerate(depth_categories)}
    
    fig = create_boxplot_by_moderator(
        data=plot_props,
        moderator_col=DEPTH_VAR,
        y="proportion",
        title="Mental State Proportions: Low vs High Depth",
        ylabel="Proportion",
        moderator_palette=depth_palette_dict,
    )
    save_figure(fig, os.path.join(FIGURES_DIR, "boxplot_depth_comparison"))
    plt.close(fig)
    print("  ✓ Depth level comparison")
    
    # 1c. NEW: Treatment effect difference by depth group
    # Show MPH vs Placebo separately for Low and High Depth
    fig = create_treatment_by_moderator_boxplot(
        data=plot_props,
        moderator_col=DEPTH_VAR,
        title="Treatment Effect by Depth Level",
        ylabel="Proportion",
        moderator_palette=depth_palette_dict,
    )
    save_figure(fig, os.path.join(FIGURES_DIR, "boxplot_treatment_by_depth"))
    plt.close(fig)
    print("  ✓ Treatment effect by depth group")
    
    # 2. Treatment effect by depth
    fig = create_treatment_effect_by_depth_plot(effects)
    save_figure(fig, os.path.join(FIGURES_DIR, "treatment_effect_by_depth"))
    plt.close(fig)
    print("  ✓ Treatment effect by depth")
    
    # 2b. NEW: Simple depth score comparison (single panel, no facets)
    # Compare depth scores between treatments (paired subjects)
    fig = create_simple_boxplot_paired(
        data=depth_scores,
        x=TREATMENT_VAR,
        y="mean_depth",
        id_col="ID",
        title="Immersion Depth: Placebo vs MPH",
        ylabel="Mean immersion score",
        xlabel="Treatment",
        palette=TREATMENT_PALETTE,
    )
    save_figure(fig, os.path.join(FIGURES_DIR, "boxplot_depth_by_treatment"))
    plt.close(fig)
    print("  ✓ Depth by treatment (simple)")
    
    # 2c. NEW: Simple depth score by mental state (single panel, no facets)
    # Aggregate across treatments to show depth by mental state
    depth_by_state = depth_scores.groupby(["ID", "probe_response"])["mean_depth"].mean().reset_index()
    fig = create_simple_boxplot_comparison(
        data=depth_by_state,
        x="probe_response",
        y="mean_depth",
        title="Immersion Depth by Mental State",
        ylabel="Mean immersion score",
        xlabel="Mental State",
        order=KEY_MENTAL_STATES,
        palette=STATE_COLORS,
    )
    save_figure(fig, os.path.join(FIGURES_DIR, "boxplot_depth_by_state"))
    plt.close(fig)
    print("  ✓ Depth by mental state (simple)")
    
    # 2d. NEW: Interaction boxplot - depth by mental state with treatment hue
    fig = create_simple_interaction_boxplot(
        data=depth_scores,
        x="probe_response",
        y="mean_depth",
        hue="treatment",
        title="Immersion Depth: Treatment × Mental State",
        ylabel="Mean immersion score",
        xlabel="Mental State",
        order=KEY_MENTAL_STATES,
        palette=TREATMENT_PALETTE,
    )
    save_figure(fig, os.path.join(FIGURES_DIR, "boxplot_depth_interaction"))
    plt.close(fig)
    print("  ✓ Depth interaction (treatment × mental state)")
    
    # 3. Depth scores by mental state
    fig = create_depth_scores_plot(depth_scores)
    save_figure(fig, os.path.join(FIGURES_DIR, "depth_scores_by_mental_state"))
    plt.close(fig)
    print("  ✓ Depth scores by mental state")

    # 4. Per-subject paired spaghetti
    fig = create_spaghetti_grid(
        depth_scores, y_col="mean_depth",
        ylabel="Mean immersion score",
        title="Immersion depth: Placebo → MPH (per subject)",
    )
    save_figure(fig, os.path.join(FIGURES_DIR, "spaghetti_depth"))
    plt.close(fig)
    print("  ✓ Per-subject spaghetti")
    
    # 4. Canonical stepped forest plots — one for CLMM (LRT) and one for ordinal GEE (Wald)
    for method, coef_file, cmp_file, out_name, title_suffix in [
        ("CLMM",
         "clmm_all_coefficients.csv",
         "clmm_model_comparison.csv",
         "forest_depth_stepped_clmm",
         "CLMM (subject-specific, LRT)"),
        ("GEE",
         "gee_all_coefficients.csv",
         "gee_model_comparison.csv",
         "forest_depth_stepped_gee",
         "Ordinal GEE (marginal, Wald)"),
    ]:
        coef_path = os.path.join(STATS_DIR, coef_file)
        cmp_path = os.path.join(STATS_DIR, cmp_file)
        if not os.path.exists(coef_path):
            print(f"  ⚠ {method}: {coef_file} not found — run 03_depth_analysis.R first")
            continue
        coefs = normalize_gee_results(pd.read_csv(coef_path))
        lrt = (
            normalize_gee_model_comparison(pd.read_csv(cmp_path))
            if os.path.exists(cmp_path) else None
        )
        fig = create_stepped_forest_plot(
            coefs,
            f"{ANALYSIS_NAME}: Stepped Model Comparison — {title_suffix}",
            lrt_results=lrt,
            formula_strings=FORMULA_STRINGS,
        )
        if fig:
            save_figure(fig, os.path.join(FIGURES_DIR, out_name))
            plt.close(fig)
            print(f"  ✓ Forest plot (stepped, {method})")
    
    # ── Combined horizontal plot (distribution + GEE forest) ─────────────────
    print("\nGenerating combined horizontal plot...")
    gee_coef_path = os.path.join(STATS_DIR, "gee_all_coefficients.csv")
    gee_cmp_path  = os.path.join(STATS_DIR, "gee_model_comparison.csv")
    if os.path.exists(gee_coef_path):
        gee_coefs = normalize_gee_results(pd.read_csv(gee_coef_path))
        # Strip method suffix so model names match canonical form expected by the plot
        gee_coefs["model"] = gee_coefs["model"].str.replace(
            r"_(gee|clmm)$", "", regex=True
        )
        gee_coefs["measure"] = "mean_depth"

        # Rename R-style GEE coefficient names to the [T.state] format that
        # create_combined_horizontal_lmm_plot uses for mental-state matching.
        import re as _re
        def _normalize_gee_coeff(coeff: str) -> str:
            m = _re.match(r"mental_state(.+)", coeff)
            if m:
                return f"probe_response[T.{m.group(1)}]"
            return coeff
        gee_coefs["coefficient"] = gee_coefs["coefficient"].apply(_normalize_gee_coeff)

        # ordLORgee parameterises as logit[P(Y≤k)] = α_k + β·x, so a positive β
        # means HIGHER probability of a lower category (= less immersed). Negate
        # non-threshold coefficients so that the forest plot reads intuitively:
        # right of zero  → more immersed than on-task,
        # left of zero   → less immersed than on-task.
        # Threshold cutpoints (beta10/beta20/beta30) are not plotted.
        is_covariate = ~gee_coefs["coefficient"].str.match(r"^beta\d+$")
        gee_coefs.loc[is_covariate, "estimate"] *= -1
        ci_lo_orig = gee_coefs.loc[is_covariate, "ci_lower"].copy()
        ci_hi_orig = gee_coefs.loc[is_covariate, "ci_upper"].copy()
        gee_coefs.loc[is_covariate, "ci_lower"] = -ci_hi_orig
        gee_coefs.loc[is_covariate, "ci_upper"] = -ci_lo_orig

        # Determine winning model: interaction only if M2 Wald test is significant
        winning_model = "M1_additive"
        if os.path.exists(gee_cmp_path):
            gee_cmp = pd.read_csv(gee_cmp_path)
            m2_row = gee_cmp[gee_cmp.get("comparison", pd.Series(dtype=str)).str.contains(
                "H2a_vs_H2b", na=False
            )]
            if not m2_row.empty:
                raw_p = float(m2_row.iloc[0].get("pvalue", m2_row.iloc[0].get("p_value", 1.0)))
                if raw_p < 0.05:
                    winning_model = "M2_interaction"

        fig = create_combined_horizontal_lmm_plot(
            data=depth_scores,
            lmm_results=gee_coefs,
            measure="mean_depth",
            measure_label="Mean immersion score (1–5)",
            model="M1_additive",
            winning_model=winning_model,
            state_order=KEY_MENTAL_STATES,
            reference_state="on-task",
            forest_xlabel="Ordinal GEE β (–log-odds of lower immersion)",
            formula_str=(
                FORMULA_STRINGS.get("M1_additive")
                + "  |  β negated: right of zero = more immersed than on-task"
            ),
            save_path=os.path.join(FIGURES_DIR, "combined_horizontal_immersion"),
        )
        plt.close(fig)
        print(f"  ✓ Combined horizontal: immersion (winner: {winning_model})")
    else:
        print("  ⚠ GEE coefficients not found — run 03_depth_analysis.R first")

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
            "depth_split": "1-2 = low, 3-4 = high",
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
