#!/usr/bin/env python3
"""
EEG Markers Analysis
====================

Analyzes preregistered and exploratory EEG markers for their relationship with
treatment (methylphenidate vs placebo) and mental state (probe response category).

Uses a stepped Linear Mixed Models approach.

Markers with ``task_filter`` in config (e.g., P1_visual, P1_auditory) are
restricted to the relevant task before fitting, and task is removed from the
formula (since there is no task variance left):

    M0: marker ~ treatment
    M1: marker ~ treatment + mental_state
    M2: marker ~ treatment * mental_state

Markers without ``task_filter`` (e.g., P3b, alpha, theta) use data from all
tasks and include a task covariate in every model step:

    M0: marker ~ treatment + task
    M1: marker ~ treatment + mental_state + task
    M2: marker ~ treatment * mental_state + task

Likelihood Ratio Tests (LRT) compare M1 vs M0 (mental-state main effect) and
M2 vs M1 (treatment × mental-state interaction).
When stratify_by_task=True in config, also runs M0→M2 separately per task
(no task covariate) for multi-task markers, saving outputs under per_task/{task_name}/.
Multiple comparison correction (Bonferroni) is applied separately within the
confirmatory and exploratory marker families.

Outputs
-------
Analysis/04_eeg/markers_analysis/outputs/
    confirmatory/
        stats/{marker}_analysis_df.csv
        stats/{marker}_lmm_stepped_results.csv
        stats/{marker}_model_comparison_lrt.csv
        stats/confirmatory_summary.csv
        figures/{marker}_{treatment,mental_states,interaction}.{png,svg}
        figures/forest_{marker}_stepped.{png,svg}
    exploratory/   (same structure)
"""

import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from scipy.stats import zscore, chi2, t as t_dist
from statsmodels.stats.multitest import multipletests

# ---------------------------------------------------------------------------
# Path setup — add the markers_analysis directory so `utils` resolves locally
# ---------------------------------------------------------------------------

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent.parent
sys.path.insert(0, str(_THIS_DIR))

# Import create_combined_horizontal_lmm_plot from behavioral utils.
# We do this before importing our local 'utils' to avoid conflicts.
# Note: Importing from Analysis.behavioral.utils will put 'utils' into sys.modules.
sys.path.insert(0, str(_REPO_ROOT / "Analysis" / "05_behavioral"))
from utils.plotting import create_combined_horizontal_lmm_plot  # noqa: E402
sys.path.pop(0)

# CRITICAL: Remove the 'utils' modules from sys.modules so that our local
# 'utils' package can be imported correctly.
for k in list(sys.modules):
    if k == "utils" or k.startswith("utils."):
        del sys.modules[k]

sys.path.insert(0, str(_THIS_DIR))

from utils import (
    REPO_ROOT, FEATURES_DIR, OUTPUT_BASE,
    CONFIRMATORY_OUTPUT_DIR, CONFIRMATORY_FIGURES_DIR, CONFIRMATORY_STATS_DIR,
    EXPLORATORY_OUTPUT_DIR, EXPLORATORY_FIGURES_DIR, EXPLORATORY_STATS_DIR,
    SUBJECTS, SESSIONS, TASKS,
    MENTAL_STATE_MAPPING, KEY_MENTAL_STATES, REFERENCE_MENTAL_STATE, REFERENCE_TREATMENT,
    MARKERS_CONFIG, CONFIRMATORY_MARKERS, EXPLORATORY_MARKERS,
    LMM_RANDOM_EFFECTS, LMM_GROUPS, LMM_OPTIMIZER, LMM_NORMALIZE, LMM_MIN_OBSERVATIONS, LMM_MIN_PROBES_PER_SESSION, LMM_STRATIFY_BY_TASK,
    OUTLIER_METHOD, OUTLIER_THRESHOLD, OUTLIER_SCOPE,
    PARTICIPANT_EXCLUSION_SD, MIN_PROBES_AFTER_REMOVAL,
    CORRECTION_METHOD, CORRECTION_ALPHA,
    DPI, TREATMENT_PALETTE, EFFECT_COLORS,
    build_analysis_df,
    remove_probe_outliers,
    remove_participant_outliers,
    create_raincloud_plot,
    save_figure,
)


# =============================================================================
# STATISTICAL ANALYSIS
# =============================================================================

def fit_lmm_full(
    df: pd.DataFrame,
    measure: str,
    formula: str,
    model_name: str,
    use_reml: bool = False,
) -> Tuple[pd.DataFrame, Optional[object]]:
    """Fit a Linear Mixed Model and return coefficients and fitted result.

    Parameters
    ----------
    df:
        Analysis dataframe for this marker.
    measure:
        Column name of the EEG marker.
    formula:
        statsmodels formula string, may contain ``{measure}`` placeholder.
    model_name:
        Label for the model (e.g., ``"M0_treatment"``).
    use_reml:
        Use REML (True) or ML (False). Use ML for LRT comparisons.

    Returns
    -------
    (coef_df, fitted_result) or (empty_df, None) if fit fails.
    """
    # Data enters here already:
    #   - filtered to KEY_MENTAL_STATES
    #   - mental_state Categorical set with REFERENCE_MENTAL_STATE first
    #   - {measure}_norm pre-computed on the full probe distribution (all states,
    #     after probe-level outlier removal) — see run_marker_analysis / run_per_roi_analysis
    analysis_df = df.dropna(subset=[f"{measure}_norm", "treatment", "task"]).copy()

    if len(analysis_df) < LMM_MIN_OBSERVATIONS:
        return pd.DataFrame(), None

    analysis_df["subject"] = analysis_df["subject"].astype(str)
    analysis_df = analysis_df.reset_index(drop=True)

    formula_str = formula.format(measure=measure)

    model = smf.mixedlm(
        formula_str,
        analysis_df,
        groups=analysis_df[LMM_GROUPS],
        re_formula=LMM_RANDOM_EFFECTS,
    )
    # Rank-deficient design (too few subjects for the number of parameters in
    # interaction models) causes a LinAlgError deep in the optimizer. Skip loudly.
    if np.linalg.matrix_rank(model.exog) < model.exog.shape[1]:
        print(f"      [{model_name}|{measure}] rank-deficient design "
              f"(rank={np.linalg.matrix_rank(model.exog)} < ncols={model.exog.shape[1]}); skipped.")
        return pd.DataFrame(), None
    res = model.fit(method=LMM_OPTIMIZER, reml=use_reml)

    rows = []
    for name in res.params.index:
        name_lower = name.lower()
        if "intercept" in name_lower or "group var" in name_lower:
            effect_type = "intercept"
        elif ":" in name:
            effect_type = "interaction"
        elif "treatment" in name_lower:
            effect_type = "treatment"
        elif "mental_state" in name_lower:
            effect_type = "mental_state"
        elif "task" in name_lower:
            effect_type = "task"
        else:
            effect_type = "other"

        rows.append({
            "model": model_name,
            "measure": measure,
            "coefficient": name,
            "estimate": res.params[name],
            "se": res.bse.get(name, np.nan),
            "pvalue": res.pvalues.get(name, np.nan),
            "tvalue": res.tvalues.get(name, np.nan),
            "df_resid": res.df_resid,
            "effect_type": effect_type,
        })

    return pd.DataFrame(rows), res


def compute_lrt(model_null: object, model_alt: object) -> Dict[str, float]:
    """Compute a Likelihood Ratio Test between two nested LMM fits.

    Parameters
    ----------
    model_null:
        Fitted null model (ML, not REML).
    model_alt:
        Fitted alternative model (ML, not REML).

    Returns
    -------
    dict with keys chi2, df, pvalue.
    """
    if model_null is None or model_alt is None:
        return {"chi2": np.nan, "df": np.nan, "pvalue": np.nan}

    lr_stat = 2 * (model_alt.llf - model_null.llf)
    df_diff = model_alt.df_modelwc - model_null.df_modelwc

    if df_diff <= 0:
        return {"chi2": np.nan, "df": 0, "pvalue": np.nan}

    pvalue = 1 - chi2.cdf(lr_stat, df_diff)
    return {"chi2": lr_stat, "df": df_diff, "pvalue": pvalue}


def run_stepped_lmm(
    df: pd.DataFrame,
    measure: str,
    include_task_in_formula: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Fit stepped LMM chain and compute LRT + AIC/BIC comparisons.

    Models (combined, include_task_in_formula=True)
    -----------------------------------------------
    M0_treatment : {measure}_norm ~ treatment + task
    M0_mindstate : {measure}_norm ~ mental_state + task   (exploratory)
    M1_additive  : {measure}_norm ~ treatment + mental_state + task
    M2_interaction: {measure}_norm ~ treatment * mental_state + task

    Models (per-task, include_task_in_formula=False)
    ------------------------------------------------
    M0_treatment : {measure}_norm ~ treatment
    M0_mindstate : {measure}_norm ~ mental_state        (exploratory)
    M1_additive  : {measure}_norm ~ treatment + mental_state
    M2_interaction: {measure}_norm ~ treatment * mental_state
    (no task covariate — df is already filtered to one task)

    Comparisons
    -----------
    LRT (nested):
        M0_treatment → M1_additive  : mental-state main effect   ("M1_vs_M0")
        M0_mindstate → M1_additive  : treatment main effect      ("M1_vs_M0_mindstate", exploratory)
        M1_additive  → M2_interaction: treatment × mental-state  ("M2_vs_M1")
    AIC / BIC (non-nested, exploratory):
        M0_treatment vs M0_mindstate : which baseline explains more?

    Parameters
    ----------
    df:
        Analysis dataframe for this marker.
    measure:
        Column name of the EEG marker.
    include_task_in_formula:
        True (default) → include ``+ task`` covariate and fit M3.
        False → omit task from all formulas (use when df is already filtered
        to a single task so the variable is constant and rank-deficient).

    Returns
    -------
    (all_results_df, model_comparison_df)
    """
    if include_task_in_formula:
        formulas = [
            ("{measure}_norm ~ treatment + task",                "M0_treatment"),
            ("{measure}_norm ~ mental_state + task",             "M0_mindstate"),
            ("{measure}_norm ~ treatment + mental_state + task", "M1_additive"),
            ("{measure}_norm ~ treatment * mental_state + task", "M2_interaction"),
        ]
    else:
        formulas = [
            ("{measure}_norm ~ treatment",                "M0_treatment"),
            ("{measure}_norm ~ mental_state",             "M0_mindstate"),
            ("{measure}_norm ~ treatment + mental_state", "M1_additive"),
            ("{measure}_norm ~ treatment * mental_state", "M2_interaction"),
        ]

    results: List[pd.DataFrame] = []
    fitted_models: Dict[str, object] = {}

    for formula, model_name in formulas:
        formula_str = formula.format(measure=measure)
        print(f"    {model_name}: {formula_str}")
        res_df, fitted = fit_lmm_full(df, measure, formula, model_name, use_reml=False)
        if len(res_df) > 0:
            res_df["formula"] = formula_str
            results.append(res_df)
            fitted_models[model_name] = fitted

    if not results:
        return pd.DataFrame(), pd.DataFrame()

    all_res = pd.concat(results, ignore_index=True)

    # FDR correction:
    # - Applied separately within each model step (M0, M1, M2)
    # - Pool restricted to meaningful predictors only (treatment, mental_state,
    #   task, interaction) — Intercept and Group Var are excluded because they
    #   are not scientific hypotheses and dilute the correction pool, making
    #   it unnecessarily strict for the predictors of interest.
    # - Intercept / Group Var rows receive pvalue_corrected = pvalue (no adjustment).

    _nuisance_re = r"Intercept|Group Var"
    all_res["pvalue_corrected"] = all_res["pvalue"].copy()  # default: no adjustment

    for model_name in all_res["model"].unique():
        model_mask = all_res["model"] == model_name

        # Identify which rows in this model are "meaningful" predictors
        is_meaningful = ~all_res["coefficient"].str.contains(
            _nuisance_re, case=False, na=False
        )
        correction_idx = all_res.index[model_mask & is_meaningful]

        pvals = all_res.loc[correction_idx, "pvalue"].values
        valid = ~np.isnan(pvals)

        if valid.sum() > 1:
            _, corrected, _, _ = multipletests(pvals[valid], method=CORRECTION_METHOD)
            corrected_full = pvals.copy()
            corrected_full[valid] = corrected
            all_res.loc[correction_idx, "pvalue_corrected"] = corrected_full
        elif valid.sum() == 1:
            # Single test: no adjustment needed
            all_res.loc[correction_idx, "pvalue_corrected"] = pvals

    all_res["significant"]           = all_res["pvalue"]           < CORRECTION_ALPHA
    all_res["significant_corrected"] = all_res["pvalue_corrected"] < CORRECTION_ALPHA

    # 95 % Wald CIs using t-quantiles (df_resid from each model fit).
    # Using t instead of the fixed 1.96 z-quantile is important with small N:
    # e.g. t(0.975, df=30) ≈ 2.04, so fixed 1.96 would underestimate CI width.
    t_crit = t_dist.ppf(1 - CORRECTION_ALPHA / 2, df=all_res["df_resid"].values)
    all_res["ci_lower"] = all_res["estimate"] - t_crit * all_res["se"]
    all_res["ci_upper"] = all_res["estimate"] + t_crit * all_res["se"]

    # LRT comparisons.
    # Design decision (intentional, not a bug): LRT p-values are NOT corrected
    # for multiple comparisons across markers.  The LRTs test model-level
    # hypotheses (does adding mental_state improve fit? does the interaction
    # matter?) and are reported as exploratory model-selection statistics
    # alongside the FDR-corrected coefficient-level tests.  Readers should
    # interpret LRT p-values with this in mind, especially when several markers
    # are significant.
    lrt_rows = []
    pairs = [
        ("M0_treatment", "M1_additive",    "M1_vs_M0",           "Mental state main effect",                          False),
        ("M0_mindstate", "M1_additive",    "M1_vs_M0_mindstate", "Treatment main effect (over mental_state baseline)", True),
        ("M1_additive",  "M2_interaction", "M2_vs_M1",           "Treatment × Mental state interaction",               False),
    ]

    def _aic_bic(fitted) -> Tuple[float, float]:
        aic = getattr(fitted, "aic", np.nan)
        bic = getattr(fitted, "bic", np.nan)
        return (
            aic if aic is not None else np.nan,
            bic if bic is not None else np.nan,
        )

    for null_name, alt_name, label, description, is_exploratory in pairs:
        if null_name in fitted_models and alt_name in fitted_models:
            lrt = compute_lrt(fitted_models[null_name], fitted_models[alt_name])
            aic_null, bic_null = _aic_bic(fitted_models[null_name])
            aic_alt, bic_alt = _aic_bic(fitted_models[alt_name])
            lrt_rows.append({
                "comparison":  label,
                "description": description,
                "null_model":  null_name,
                "alt_model":   alt_name,
                "null_llf":    fitted_models[null_name].llf,
                "alt_llf":     fitted_models[alt_name].llf,
                "chi2":        lrt["chi2"],
                "df":          lrt["df"],
                "pvalue":      lrt["pvalue"],
                "aic_null":    aic_null,
                "aic_alt":     aic_alt,
                "bic_null":    bic_null,
                "bic_alt":     bic_alt,
                "delta_aic":   aic_alt - aic_null,
                "delta_bic":   bic_alt - bic_null,
                "exploratory": is_exploratory,
                "significant": (
                    lrt["pvalue"] < CORRECTION_ALPHA
                    if not np.isnan(lrt["pvalue"]) else False
                ),
            })

    # Non-nested AIC/BIC comparison between the two M0 baselines (exploratory).
    # Negative delta_aic means M0_mindstate fits better than M0_treatment.
    # Descriptive winner via |Δ| > 2 rule of thumb (Burnham & Anderson 2002);
    # NOT a test — used only for visual highlighting / reporting.
    winner_aic = winner_bic = ""
    if "M0_treatment" in fitted_models and "M0_mindstate" in fitted_models:
        aic_tx, bic_tx = _aic_bic(fitted_models["M0_treatment"])
        aic_ms, bic_ms = _aic_bic(fitted_models["M0_mindstate"])
        d_aic_m0 = aic_ms - aic_tx
        d_bic_m0 = bic_ms - bic_tx
        winner_aic = (
            "M0_mindstate" if pd.notna(d_aic_m0) and d_aic_m0 < -2
            else "M0_treatment" if pd.notna(d_aic_m0) and d_aic_m0 > 2
            else "tie"
        )
        winner_bic = (
            "M0_mindstate" if pd.notna(d_bic_m0) and d_bic_m0 < -2
            else "M0_treatment" if pd.notna(d_bic_m0) and d_bic_m0 > 2
            else "tie"
        )
        lrt_rows.append({
            "comparison":  "M0_mindstate_vs_M0_treatment",
            "description": "AIC/BIC comparison (non-nested, exploratory)",
            "null_model":  "M0_treatment",
            "alt_model":   "M0_mindstate",
            "null_llf":    fitted_models["M0_treatment"].llf,
            "alt_llf":     fitted_models["M0_mindstate"].llf,
            "chi2":        np.nan,
            "df":          np.nan,
            "pvalue":      np.nan,
            "aic_null":    aic_tx,
            "aic_alt":     aic_ms,
            "bic_null":    bic_tx,
            "bic_alt":     bic_ms,
            "delta_aic":   d_aic_m0,
            "delta_bic":   d_bic_m0,
            "exploratory": True,
            "significant": False,
        })

    model_comparison = pd.DataFrame(lrt_rows) if lrt_rows else pd.DataFrame()
    if not model_comparison.empty:
        model_comparison["winner_M0_aic"] = winner_aic
        model_comparison["winner_M0_bic"] = winner_bic
    return all_res, model_comparison


# =============================================================================
# VISUALIZATION
# =============================================================================

def create_marker_plots(
    df: pd.DataFrame,
    measure: str,
    figures_dir: Path,
) -> None:
    """Create three raincloud plots for a single EEG marker.

    Plots produced:
    1. Treatment effect (collapsed across mental states)
    2. Mental state effect (collapsed across treatments)
    3. Treatment × Mental state interaction

    Parameters
    ----------
    df:
        Analysis dataframe for this marker.
    measure:
        Column name of the EEG marker.
    figures_dir:
        Directory where PNG and SVG files are written.
    """
    analysis_df = df[df["mental_state"].isin(KEY_MENTAL_STATES)].copy()
    label = measure.replace("_", " ").title()

    # 1. Treatment effect
    plot_data = (
        analysis_df.dropna(subset=[measure])
        .groupby(["subject", "treatment"])
        .agg({measure: "mean"})
        .reset_index()
    )
    if len(plot_data) > 0:
        fig, _ = create_raincloud_plot(
            data=plot_data, x="treatment", y=measure, hue=None,
            title=f"{label} — Treatment Effect",
            ylabel=label,
            save_path=str(figures_dir / f"{measure}_treatment"),
        )
        plt.close(fig)

    # 2. Mental state effect
    plot_data = (
        analysis_df.dropna(subset=[measure])
        .groupby(["subject", "mental_state"])
        .agg({measure: "mean"})
        .reset_index()
    )
    if len(plot_data) > 0:
        fig, _ = create_raincloud_plot(
            data=plot_data, x="mental_state", y=measure, hue=None,
            title=f"{label} — Mental States",
            ylabel=label,
            save_path=str(figures_dir / f"{measure}_mental_states"),
        )
        plt.close(fig)

    # 3. Interaction
    plot_data = (
        analysis_df.dropna(subset=[measure])
        .groupby(["subject", "treatment", "mental_state"])
        .agg({measure: "mean"})
        .reset_index()
    )
    if len(plot_data) > 0:
        fig, _ = create_raincloud_plot(
            data=plot_data, x="mental_state", y=measure, hue="treatment",
            title=f"{label} — Treatment × Mental State",
            ylabel=label,
            save_path=str(figures_dir / f"{measure}_interaction"),
        )
        plt.close(fig)


def create_stepped_forest_plot(
    results: pd.DataFrame,
    title: str,
    lrt_results: Optional[pd.DataFrame] = None,
) -> Optional[plt.Figure]:
    """Create a faceted forest plot across the stepped LMM chain.

    Default panel order:
        M0_treatment | M0_mindstate | M1_additive | M2_interaction
    M0_mindstate is the exploratory mental-state-only baseline; the panel
    is filtered out automatically when absent from the data (older runs
    that pre-date its addition continue to render as a 3-panel plot).

    Annotations per panel:
    - LRT(s) for every nested null model whose alt_model is this panel
      (the M1 panel therefore shows two LRT lines: vs M0_treatment —
      mental-state main effect — and vs M0_mindstate — treatment main
      effect, exploratory).
    - ΔAIC / ΔBIC vs M0_treatment on the M0_mindstate panel (the two
      M0 baselines are not nested, so a likelihood-ratio test is not
      applicable; AIC/BIC are surfaced instead, marked exploratory).

    Parameters
    ----------
    results:
        Stepped LMM results dataframe.
    title:
        Figure suptitle.

    Returns
    -------
    plt.Figure or None if no plottable data.
    """
    effects = results[
        ~results["coefficient"].str.contains("Intercept|Group Var", case=False, na=False)
    ].copy()

    if len(effects) == 0:
        return None

    model_labels = {
        "M0_treatment":  "M0  Treatment Only",
        "M0_mindstate":  "M0  Mental State Only",
        "M1_additive":   "M1  Additive",
        "M2_interaction": "M2  Treatment × Mental State",
    }
    models = [
        m for m in [
            "M0_treatment", "M0_mindstate", "M1_additive", "M2_interaction",
        ]
        if m in effects["model"].unique()
    ]
    n_models = len(models)
    if n_models == 0:
        return None

    fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 8), sharey=False)
    if n_models == 1:
        axes = [axes]

    pval_col = "pvalue_corrected" if "pvalue_corrected" in effects.columns else "pvalue"
    effect_order_map = {"treatment": 0, "mental_state": 1, "task": 2, "interaction": 3, "other": 4}

    # Resolve descriptive winner of the two M0 baselines (if reported).
    # winner_M0_aic / winner_M0_bic are stamped per-row by run_stepped_lmm
    # and are used here only to draw a thick coloured border around the
    # winning panel — NOT as a confirmatory test.
    winner_aic = winner_bic = ""
    if lrt_results is not None and not lrt_results.empty:
        if "winner_M0_aic" in lrt_results.columns:
            vals = lrt_results["winner_M0_aic"].dropna().unique()
            winner_aic = str(vals[0]) if len(vals) == 1 else ""
        if "winner_M0_bic" in lrt_results.columns:
            vals = lrt_results["winner_M0_bic"].dropna().unique()
            winner_bic = str(vals[0]) if len(vals) == 1 else ""

    for ax_idx, model in enumerate(models):
        ax = axes[ax_idx]
        model_data = effects[effects["model"] == model].copy()
        model_data["_order"] = model_data["effect_type"].map(effect_order_map).fillna(5)
        model_data = model_data.sort_values(["_order", "coefficient"]).reset_index(drop=True)

        for i, (_, row) in enumerate(model_data.iterrows()):
            estimate  = row["estimate"]
            ci_lower  = row.get("ci_lower", estimate - 1.96 * row.get("se", 0))
            ci_upper  = row.get("ci_upper", estimate + 1.96 * row.get("se", 0))
            is_sig    = row[pval_col] < CORRECTION_ALPHA if pd.notna(row[pval_col]) else False
            color     = EFFECT_COLORS.get(row.get("effect_type", "other"), "#666666")
            alpha_val = 1.0 if is_sig else 0.4
            linestyle = "-"  if is_sig else "--"
            marker    = "o"  if is_sig else "s"

            ax.plot([ci_lower, ci_upper], [i, i],
                    color=color, linestyle=linestyle, linewidth=2.5, alpha=alpha_val)
            ax.scatter(estimate, i,
                       color=color, s=100, marker=marker,
                       zorder=10, alpha=alpha_val, edgecolors="black", linewidths=1)

        ax.axvline(0, color="#666666", linestyle="--", linewidth=1, alpha=0.7)
        ax.set_yticks(range(len(model_data)))

        labels = []
        for _, row in model_data.iterrows():
            coef = row["coefficient"]
            coef = coef.replace("treatment[T.Methylphenidate]", "MPH")
            coef = coef.replace("mental_state[T.", "").replace("]", "")
            coef = coef.replace("task[T.", "").replace("]", "")
            coef = coef.replace(":", " × ")
            labels.append(coef)

        ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlabel("Estimate β (95% CI)", fontsize=11)

        title_text = model_labels.get(model, model)
        # Show formula RHS under the model name for transparency
        if "formula" in model_data.columns:
            formula_vals = model_data["formula"].dropna()
            if len(formula_vals) > 0:
                rhs = formula_vals.iloc[0].split("~", 1)[-1].strip()
                title_text += f"\n{rhs}"

        if lrt_results is not None and "comparison" in lrt_results.columns:
            # Collect every LRT row whose alt_model matches this panel —
            # M1_additive may host both M1_vs_M0 and M1_vs_M0_mindstate.
            lrt_rows_for_panel: List[pd.Series] = []
            if "alt_model" in lrt_results.columns:
                cand = lrt_results[lrt_results["alt_model"] == model].copy()
                cand_valid = cand[cand["pvalue"].notna()]
                # Non-exploratory first, then exploratory
                if "exploratory" in cand_valid.columns:
                    is_explor = cand_valid["exploratory"].fillna(False).astype(bool)
                    cand_valid = pd.concat(
                        [cand_valid[~is_explor], cand_valid[is_explor]],
                        ignore_index=True,
                    )
                lrt_rows_for_panel = [r for _, r in cand_valid.iterrows()]

            for r in lrt_rows_for_panel:
                chi2   = r.get("chi2", np.nan)
                pval   = r.get("pvalue", np.nan)
                df_val = r.get("df", np.nan)
                if pd.notna(pval) and pd.notna(chi2) and pd.notna(df_val):
                    p_str    = f"p={pval:.3f}" if pval >= 0.001 else "p<0.001"
                    sig_mark = "*" if pval < CORRECTION_ALPHA else ""
                    null_lbl = str(r.get("null_model", ""))
                    is_explor = bool(r.get("exploratory", False))
                    tag = " (exploratory)" if is_explor else ""
                    prefix = f"LRT vs {null_lbl}" if null_lbl else "LRT"
                    title_text += f"\n{prefix}: χ²({int(df_val)})={chi2:.2f}, {p_str}{sig_mark}{tag}"

            # ΔAIC / ΔBIC line for the M0_mindstate panel — non-nested so
            # only AIC/BIC are valid (LRT does not apply between the two M0).
            if model == "M0_mindstate":
                aic_row = lrt_results[
                    lrt_results["comparison"] == "M0_mindstate_vs_M0_treatment"
                ]
                if not aic_row.empty and "delta_aic" in aic_row.columns and "delta_bic" in aic_row.columns:
                    d_aic = aic_row["delta_aic"].values[0]
                    d_bic = aic_row["delta_bic"].values[0]
                    if pd.notna(d_aic) and pd.notna(d_bic):
                        title_text += (
                            f"\nΔAIC={d_aic:+.2f}, ΔBIC={d_bic:+.2f} "
                            f"vs M0_treatment (exploratory)"
                        )

            # LL line: first panel uses null_llf of any LRT that has it as
            # null_model; later panels use alt_llf of their own LRT.
            if model == "M0_treatment":
                ref_row = lrt_results[
                    lrt_results.get("null_model") == "M0_treatment"
                ] if "null_model" in lrt_results.columns else lrt_results[
                    lrt_results["comparison"] == "M1_vs_M0"
                ]
                if not ref_row.empty and "null_llf" in ref_row.columns:
                    llf = ref_row["null_llf"].dropna()
                    if not llf.empty:
                        title_text += f"\nLL(M0_tx)={llf.values[0]:.2f}"
            elif lrt_rows_for_panel:
                r = lrt_rows_for_panel[0]
                if "alt_llf" in r.index and pd.notna(r["alt_llf"]):
                    short_name = (
                        model.replace("M0_treatment", "M0_tx")
                             .replace("M0_mindstate", "M0_ms")
                             .replace("_additive", "")
                             .replace("_interaction", "")
                    )
                    title_text += f"\nLL({short_name})={r['alt_llf']:.2f}"
        
        # Winner-of-M0 highlight (descriptive, exploratory) — thick coloured
        # border + "★ Best baseline" tag in title for the winner by ΔAIC.
        is_winner_panel = bool(
            winner_aic and winner_aic != "tie" and model == winner_aic
        )
        if is_winner_panel:
            agree = (winner_bic == winner_aic)
            star_tag = "★ Best baseline (AIC"
            star_tag += " & BIC)" if agree else f", BIC: {winner_bic or 'n/a'})"
            title_text += f"\n{star_tag}"

        ax.set_title(title_text, fontsize=12, fontweight="bold")
        ax.grid(axis="x", alpha=0.3)
        ax.invert_yaxis()
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if is_winner_panel:
            for side in ("left", "bottom"):
                ax.spines[side].set_linewidth(3.0)
                ax.spines[side].set_color("#1f77b4")

    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    return fig


# =============================================================================
# PER-ROI RUNNER (exploratory only)
# =============================================================================

def run_per_roi_analysis(
    marker_name: str,
    marker_cfg: Dict,
    full_df: pd.DataFrame,
    per_roi_stats_dir: Path,
    per_roi_figures_dir: Path,
) -> Optional[pd.DataFrame]:
    """Run a separate stepped LMM for each individual ROI of a marker.

    Instead of averaging across ROIs (as done in the main analysis), this runs
    one analysis per ROI and saves results under outputs/exploratory/per_roi/.
    Useful for understanding which spatial regions drive an exploratory effect.

    Parameters
    ----------
    marker_name:
        Marker name (used as prefix for output files).
    marker_cfg:
        Marker configuration dict (must contain ``column_prefix`` and ``rois``).
    full_df:
        Full raw dataframe already loaded and treatment-joined (contains all
        ROI columns).
    per_roi_stats_dir:
        Directory for per-ROI stats CSVs.
    per_roi_figures_dir:
        Directory for per-ROI forest plots.

    Returns
    -------
    Combined per-ROI LMM results dataframe, or None.
    """
    prefix = marker_cfg["column_prefix"]
    rois = marker_cfg["rois"]
    all_roi_results: List[pd.DataFrame] = []

    for roi in rois:
        roi_col_src = f"{prefix}_{roi}_trimmean"
        roi_measure = f"{marker_name}__{roi}"

        if roi_col_src not in full_df.columns:
            print(f"      [per-ROI] Column not found, skipping: {roi_col_src}")
            continue

        # full_df retains all mental states so normalisation is computed on
        # the full probe distribution (mirroring the main analysis pipeline).
        roi_df = full_df.copy()
        roi_df[roi_measure] = roi_df[roi_col_src]
        roi_df = roi_df.dropna(subset=[roi_measure, "treatment", "task"]).copy()

        roi_norm_col = f"{roi_measure}_norm"
        if LMM_NORMALIZE == "global":
            roi_df[roi_norm_col] = zscore(roi_df[roi_measure], nan_policy="omit")
        elif LMM_NORMALIZE:
            roi_df[roi_norm_col] = roi_df.groupby("subject")[roi_measure].transform(
                lambda x: zscore(x, nan_policy="omit")
            )
        else:
            roi_df[roi_norm_col] = roi_df[roi_measure]

        # Filter to key mental states and set ordered Categorical
        roi_df = roi_df[roi_df["mental_state"].isin(KEY_MENTAL_STATES)].copy()
        other_states = [s for s in KEY_MENTAL_STATES if s != REFERENCE_MENTAL_STATE]
        roi_df["mental_state"] = pd.Categorical(
            roi_df["mental_state"],
            categories=[REFERENCE_MENTAL_STATE] + other_states,
            ordered=False,
        )

        if len(roi_df) < LMM_MIN_OBSERVATIONS:
            print(f"      [per-ROI] {roi}: skipping (only {len(roi_df)} obs)")
            continue

        print(f"      [per-ROI] {roi}: fitting stepped LMM...")
        res, lrt = run_stepped_lmm(roi_df, roi_measure)

        if len(res) > 0:
            res["roi"] = roi
            res["base_marker"] = marker_name
            res.to_csv(per_roi_stats_dir / f"{marker_name}_{roi}_lmm_stepped_results.csv",
                       index=False)
            all_roi_results.append(res)

        if len(lrt) > 0:
            lrt["measure"] = roi_measure
            lrt["roi"] = roi
            lrt.to_csv(per_roi_stats_dir / f"{marker_name}_{roi}_model_comparison_lrt.csv",
                       index=False)

        if len(res) > 0:
            label = f"{marker_name.replace('_', ' ').title()} — {roi.replace('_', ' ').title()}"
            fig = create_stepped_forest_plot(res, f"EEG Markers (per ROI): {label}", lrt_results=lrt)
            if fig:
                save_figure(fig, str(per_roi_figures_dir / f"forest_{marker_name}_{roi}_stepped"))
                plt.close(fig)

    if not all_roi_results:
        return None

    combined = pd.concat(all_roi_results, ignore_index=True)
    combined.to_csv(per_roi_stats_dir / f"{marker_name}_all_rois_summary.csv", index=False)
    print(f"      [per-ROI] Saved summary for {len(rois)} ROIs.")
    return combined


# =============================================================================
# PER-MARKER RUNNER
# =============================================================================

def run_marker_analysis(
    marker_name: str,
    marker_cfg: Dict,
    figures_dir: Path,
    stats_dir: Path,
    data_cache: Dict,
) -> Optional[pd.DataFrame]:
    """Run the full analysis pipeline for one EEG marker.

    Parameters
    ----------
    marker_name:
        Key from config.yaml ``markers`` dict.
    marker_cfg:
        Marker config dict.
    figures_dir:
        Output directory for figures.
    stats_dir:
        Output directory for stats CSVs.
    data_cache:
        Mutable dict; reused across markers to avoid re-loading same epoch_type.

    Returns
    -------
    pd.DataFrame with stepped LMM results, or None if the marker was skipped.
    """
    print(f"\n  Marker: {marker_name}  ({marker_cfg['analysis_type']})")

    # Build analysis dataframe — keep ALL mental states so that within-subject
    # z-score normalisation is computed on the full probe distribution before
    # filtering to key states (avoids bias introduced by normalising on a
    # subset of the mental-state space).
    df = build_analysis_df(
        features_dir=FEATURES_DIR,
        marker_name=marker_name,
        marker_cfg=marker_cfg,
        mental_state_mapping=MENTAL_STATE_MAPPING,
        key_mental_states=KEY_MENTAL_STATES,
        reference_mental_state=REFERENCE_MENTAL_STATE,
        reference_treatment=REFERENCE_TREATMENT,
        subjects=SUBJECTS,
        sessions=SESSIONS,
        tasks=TASKS,
        _cache=data_cache,
        filter_to_key_states=False,
    )

    if len(df) < LMM_MIN_OBSERVATIONS:
        print(f"    Skipping: only {len(df)} observations (min={LMM_MIN_OBSERVATIONS})")
        return None

    # Apply task_filter if the marker is modality-specific (e.g., visual-only ERP).
    # Filtering here (after loading) keeps the data pipeline uniform; filtered markers
    # run M0→M2 without a task covariate because task is constant in the sample.
    task_filter = marker_cfg.get("task_filter")
    if task_filter is not None:
        df = df[df["task"].isin(task_filter)].copy()
        print(f"    Task filter applied: {task_filter} → {len(df)} obs")
        if len(df) < LMM_MIN_OBSERVATIONS:
            print(f"    Skipping: only {len(df)} observations after task filter")
            return None

    n_unique_tasks = df["task"].nunique()
    # Include task covariate only when the sample spans multiple tasks
    include_task_in_formula = n_unique_tasks > 1
    if not include_task_in_formula:
        print(f"    Single-task sample ({df['task'].iloc[0]}) — M0→M2 without task covariate.")

    # Minimum-probes-per-session filter — mirrors 00_prepare_*_dataset.py in other pipelines.
    if LMM_MIN_PROBES_PER_SESSION is not None:
        counts = df.groupby(["subject", "session"]).size()
        bad = counts[counts < LMM_MIN_PROBES_PER_SESSION].reset_index()
        bad_subjects = set(bad["subject"].unique())
        if bad_subjects:
            print(f"    Min probes/session filter (<{LMM_MIN_PROBES_PER_SESSION}): "
                  f"dropping {len(bad_subjects)} subject(s): {sorted(bad_subjects)}")
            df = df[~df["subject"].isin(bad_subjects)].copy()
        if len(df) < LMM_MIN_OBSERVATIONS:
            print(f"    Skipping: only {len(df)} observations after min-probes filter")
            return None

    n_before = len(df)
    n_subjects_before = df["subject"].nunique()

    # Probe-level outlier removal (per-subject × task) — before normalisation
    # so that outliers do not distort the per-subject reference distribution.
    if OUTLIER_METHOD != "none":
        df, n_probe_removed = remove_probe_outliers(
            df, marker_name, OUTLIER_METHOD, OUTLIER_THRESHOLD, scope=OUTLIER_SCOPE
        )
        print(f"    Probe outliers removed: {n_probe_removed} / {n_before} "
              f"({OUTLIER_METHOD}, threshold={OUTLIER_THRESHOLD}, scope={OUTLIER_SCOPE})")
    else:
        n_probe_removed = 0

    # Normalization on the FULL probe distribution (all mental states, after
    # outlier removal) before filtering to key states, so the reference
    # distribution is not biased by which mental states are included in the LMM.
    norm_col = f"{marker_name}_norm"
    if LMM_NORMALIZE == "global":
        df[norm_col] = zscore(df[marker_name], nan_policy="omit")
    elif LMM_NORMALIZE:
        df[norm_col] = df.groupby("subject")[marker_name].transform(
            lambda x: zscore(x, nan_policy="omit")
        )
    else:
        df[norm_col] = df[marker_name]

    # Filter to key mental states and create ordered Categorical with reference
    df = df[df["mental_state"].isin(KEY_MENTAL_STATES)].copy()
    other_states = [s for s in KEY_MENTAL_STATES if s != REFERENCE_MENTAL_STATE]
    df["mental_state"] = pd.Categorical(
        df["mental_state"],
        categories=[REFERENCE_MENTAL_STATE] + other_states,
        ordered=False,
    )

    # Participant-level exclusion (after key-state filter so probe counts and
    # subject means reflect the analysis sample)
    if PARTICIPANT_EXCLUSION_SD is not None:
        df, excluded_subjects = remove_participant_outliers(
            df, marker_name, PARTICIPANT_EXCLUSION_SD, MIN_PROBES_AFTER_REMOVAL
        )
        if excluded_subjects:
            print(f"    Participants excluded: {excluded_subjects} "
                  f"(>{PARTICIPANT_EXCLUSION_SD} SD or <{MIN_PROBES_AFTER_REMOVAL} probes)")
    else:
        excluded_subjects = []

    n_after = len(df)
    print(f"    {n_after} observations, {df['subject'].nunique()} participants "
          f"(removed {n_before - n_after} total probe-rows, "
          f"{n_subjects_before - df['subject'].nunique()} participants)")

    # Save per-probe analysis dataframe
    df.to_csv(stats_dir / f"{marker_name}_analysis_df.csv", index=False)

    # Stepped LMM: M0 → M1 → M2_interaction (task covariate added when multi-task)
    step_desc = "M0 → M1 → M2 (+ task)" if include_task_in_formula else "M0 → M1 → M2"
    print(f"    Fitting stepped LMM ({step_desc})...")
    results, lrt = run_stepped_lmm(df, marker_name, include_task_in_formula=include_task_in_formula)

    if len(results) > 0:
        results.to_csv(stats_dir / f"{marker_name}_lmm_stepped_results.csv", index=False)
        print(f"    Saved: {marker_name}_lmm_stepped_results.csv")

    if len(lrt) > 0:
        lrt["measure"] = marker_name
        lrt.to_csv(stats_dir / f"{marker_name}_model_comparison_lrt.csv", index=False)
        print(f"    Saved: {marker_name}_model_comparison_lrt.csv")

    # Raincloud plots
    print("    Generating raincloud plots...")
    create_marker_plots(df, marker_name, figures_dir)
    print(f"    Saved: {marker_name}_{{treatment,mental_states,interaction}}.{{png,svg}}")

    # Forest plot
    if len(results) > 0:
        label = marker_name.replace("_", " ").title()
        fig = create_stepped_forest_plot(results, f"EEG Markers: {label}", lrt_results=lrt)
        if fig:
            save_figure(fig, str(figures_dir / f"forest_{marker_name}_stepped"))
            plt.close(fig)
            print(f"    Saved: forest_{marker_name}_stepped.{{png,svg}}")

    # Combined horizontal LMM plot
    if len(results) > 0:
        # EEG analysis_df uses 'subject'/'mental_state'; rename to match the
        # plotting function's expected column contract before passing.
        _plot_df = df.rename(columns={"subject": "ID", "mental_state": "probe_response"})
        _plot_df[marker_name] = _plot_df[f"{marker_name}_norm"]
        _display_label = marker_cfg.get("label", marker_name.replace("_", " ").title())

        # Activate interaction layout when M2 significantly improves over M1 (LRT).
        # Both single-task and multi-task pipelines now use the same model name
        # (M2_interaction) and the same comparison key (M2_vs_M1).
        _wm = "M1_additive"
        if len(lrt) > 0 and "comparison" in lrt.columns and "significant" in lrt.columns:
            _m2 = lrt[lrt["comparison"] == "M2_vs_M1"]
            if not _m2.empty and bool(_m2.iloc[0].get("significant", False)):
                _wm = "M2_interaction"

        _fig = create_combined_horizontal_lmm_plot(
            data=_plot_df, lmm_results=results, measure=marker_name,
            measure_label=f"{_display_label} (norm.)",
            model="M1_additive", winning_model=_wm,
            state_order=KEY_MENTAL_STATES,
            reference_state=REFERENCE_MENTAL_STATE,
            save_path=str(figures_dir / f"combined_horizontal_{marker_name}"),
        )
        plt.close(_fig)
        print(f"    Saved: combined_horizontal_{marker_name}.{{png,svg}} (winner: {_wm})")

    # Per-task stratified analysis / output mirroring.
    # - Single-task markers (task_filter set): the main analysis already ran on
    #   the task-filtered data; mirror stats and forest to per_task/{task}/ for
    #   structural consistency with multi-task markers.
    # - Multi-task markers: re-fit M0→M2 per task (no task covariate).
    #   Normalization is global so coefficients remain comparable across tasks.
    if LMM_STRATIFY_BY_TASK and n_unique_tasks == 1 and task_filter is not None:
        _task_name = df["task"].iloc[0]
        _task_stats_dir   = stats_dir.parent   / "per_task" / _task_name / "stats"
        _task_figures_dir = figures_dir.parent / "per_task" / _task_name / "figures"
        _task_stats_dir.mkdir(parents=True, exist_ok=True)
        _task_figures_dir.mkdir(parents=True, exist_ok=True)

        if len(results) > 0:
            results.to_csv(
                _task_stats_dir / f"{marker_name}_lmm_stepped_results.csv", index=False
            )
        if len(lrt) > 0:
            lrt.to_csv(
                _task_stats_dir / f"{marker_name}_model_comparison_lrt.csv", index=False
            )
        if len(results) > 0:
            _label = f"{marker_name.replace('_', ' ').title()} — {_task_name}"
            _fig = create_stepped_forest_plot(
                results,
                f"EEG Markers ({_task_name}): {_label}",
                lrt_results=lrt,
            )
            if _fig:
                save_figure(_fig, str(_task_figures_dir / f"forest_{marker_name}_stepped"))
                plt.close(_fig)
                print(f"    [per-task|{_task_name}] saved forest plot")

    if LMM_STRATIFY_BY_TASK and n_unique_tasks > 1:
        for task_name in TASKS:
            task_df = df[df["task"] == task_name].copy()
            n_task = len(task_df)
            if n_task < LMM_MIN_OBSERVATIONS:
                print(f"    [per-task|{task_name}] skipping: only {n_task} obs")
                continue

            task_stats_dir   = stats_dir.parent   / "per_task" / task_name / "stats"
            task_figures_dir = figures_dir.parent / "per_task" / task_name / "figures"
            task_stats_dir.mkdir(parents=True, exist_ok=True)
            task_figures_dir.mkdir(parents=True, exist_ok=True)

            print(f"    [per-task|{task_name}] {n_task} obs — fitting M0→M2 (no task covariate)...")
            task_results, task_lrt = run_stepped_lmm(
                task_df, marker_name, include_task_in_formula=False
            )

            if len(task_results) > 0:
                task_results.to_csv(
                    task_stats_dir / f"{marker_name}_lmm_stepped_results.csv", index=False
                )
            if len(task_lrt) > 0:
                task_lrt["measure"] = marker_name
                task_lrt.to_csv(
                    task_stats_dir / f"{marker_name}_model_comparison_lrt.csv", index=False
                )

            if len(task_results) > 0:
                label = f"{marker_name.replace('_', ' ').title()} — {task_name}"
                fig = create_stepped_forest_plot(
                    task_results,
                    f"EEG Markers ({task_name}): {label}",
                    lrt_results=task_lrt,
                )
                if fig:
                    save_figure(fig, str(task_figures_dir / f"forest_{marker_name}_stepped"))
                    plt.close(fig)
                    print(f"    [per-task|{task_name}] saved forest plot")

    # Per-ROI analysis (exploratory markers only, when enabled in config)
    if marker_cfg.get("analyze_per_roi", False):
        epoch_type = marker_cfg["epoch_type"]
        raw_cached = data_cache.get(epoch_type)
        if raw_cached is not None:
            # Build mental_state column on the cached raw df.
            # Do NOT filter to key_mental_states here — run_per_roi_analysis
            # will do that inside the ROI loop AFTER computing per-ROI z-score
            # normalisation on the full probe distribution.
            raw_for_roi = raw_cached.copy()
            if "content" in raw_for_roi.columns:
                raw_for_roi["mental_state"] = raw_for_roi["content"].map(MENTAL_STATE_MAPPING)
            else:
                raw_for_roi["mental_state"] = raw_for_roi["file_label"].map(
                    {"onTask": "on-task", "offTask": "off-task"}
                )
            raw_for_roi = raw_for_roi.dropna(subset=["treatment", "task"]).copy()

            per_roi_stats_dir   = stats_dir.parent  / "per_roi" / "stats"
            per_roi_figures_dir = figures_dir.parent / "per_roi" / "figures"
            per_roi_stats_dir.mkdir(parents=True, exist_ok=True)
            per_roi_figures_dir.mkdir(parents=True, exist_ok=True)

            print(f"    Running per-ROI analysis...")
            run_per_roi_analysis(
                marker_name=marker_name,
                marker_cfg=marker_cfg,
                full_df=raw_for_roi,
                per_roi_stats_dir=per_roi_stats_dir,
                per_roi_figures_dir=per_roi_figures_dir,
            )
        else:
            print(f"    [per-ROI] Raw data not in cache; skipping per-ROI analysis.")

    return results


# =============================================================================
# SUMMARY ACROSS MARKERS
# =============================================================================

def save_summary(all_results: List[pd.DataFrame], stats_dir: Path, label: str) -> None:
    """Concatenate all marker results and save a summary CSV.

    Parameters
    ----------
    all_results:
        List of stepped LMM result dataframes (one per marker).
    stats_dir:
        Directory to write ``{label}_summary.csv``.
    label:
        ``"confirmatory"`` or ``"exploratory"``.
    """
    if not all_results:
        return
    summary = pd.concat(all_results, ignore_index=True)
    summary.to_csv(stats_dir / f"{label}_summary.csv", index=False)
    print(f"\n  Summary saved: {stats_dir / f'{label}_summary.csv'}")


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    """Run EEG markers analysis pipeline."""
    print("=" * 80)
    print("EEG MARKERS ANALYSIS")
    print("=" * 80)

    # Ensure output directories exist
    for d in [
        CONFIRMATORY_OUTPUT_DIR, CONFIRMATORY_FIGURES_DIR, CONFIRMATORY_STATS_DIR,
        EXPLORATORY_OUTPUT_DIR,  EXPLORATORY_FIGURES_DIR,  EXPLORATORY_STATS_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)

    # Shared cache to avoid re-loading the same epoch_type data multiple times
    data_cache: Dict = {}

    # ── Confirmatory markers ────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("CONFIRMATORY MARKERS")
    print("─" * 60)

    confirmatory_results: List[pd.DataFrame] = []
    for marker_name in CONFIRMATORY_MARKERS:
        marker_cfg = MARKERS_CONFIG[marker_name]
        res = run_marker_analysis(
            marker_name=marker_name,
            marker_cfg=marker_cfg,
            figures_dir=CONFIRMATORY_FIGURES_DIR,
            stats_dir=CONFIRMATORY_STATS_DIR,
            data_cache=data_cache,
        )
        if res is not None and len(res) > 0:
            confirmatory_results.append(res)

    save_summary(confirmatory_results, CONFIRMATORY_STATS_DIR, "confirmatory")

    # ── Exploratory markers ─────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("EXPLORATORY MARKERS")
    print("─" * 60)

    exploratory_results: List[pd.DataFrame] = []
    for marker_name in EXPLORATORY_MARKERS:
        marker_cfg = MARKERS_CONFIG[marker_name]
        res = run_marker_analysis(
            marker_name=marker_name,
            marker_cfg=marker_cfg,
            figures_dir=EXPLORATORY_FIGURES_DIR,
            stats_dir=EXPLORATORY_STATS_DIR,
            data_cache=data_cache,
        )
        if res is not None and len(res) > 0:
            exploratory_results.append(res)

    save_summary(exploratory_results, EXPLORATORY_STATS_DIR, "exploratory")

    print("\n" + "=" * 80)
    print("EEG MARKERS ANALYSIS COMPLETE")
    print(f"  Confirmatory outputs: {CONFIRMATORY_OUTPUT_DIR}")
    print(f"  Exploratory outputs:  {EXPLORATORY_OUTPUT_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    main()
