"""
Shared statistical utilities for behavioral analysis pipeline.

This module provides standardized functions for:
- Multiple comparison correction
- Results formatting
- Statistical model helpers

All analysis scripts (01-09) should use these functions to ensure
consistent statistical handling across the pipeline.
"""

import re
from typing import Dict, List, Optional, Tuple, Union
import pandas as pd
import numpy as np
from scipy import stats as scipy_stats

from .config import CORRECTION_METHOD, CORRECTION_ALPHA


def apply_multiple_comparison_correction(
    pvalues: Union[pd.Series, np.ndarray, List[float]],
    method: str = CORRECTION_METHOD,
    alpha: float = CORRECTION_ALPHA
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply multiple comparison correction to p-values.

    This is the standard correction function used across all analysis
    scripts. It ensures consistent handling of multiple comparisons.

    Parameters
    ----------
    pvalues : array-like
        Uncorrected p-values.
    method : str
        Correction method: 'bonferroni', 'holm', 'fdr_bh', 'none'.
        Default from config.yaml.
    alpha : float
        Significance threshold. Default from config.yaml.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        (corrected_pvalues, significant_mask)

    Examples
    --------
    >>> pvals = [0.01, 0.03, 0.05, 0.10]
    >>> corrected, significant = apply_multiple_comparison_correction(pvals)
    """
    pvalues = np.asarray(pvalues)
    n = len(pvalues)

    if method == "none" or n == 0:
        return pvalues, pvalues < alpha

    if method == "bonferroni":
        corrected = np.minimum(pvalues * n, 1.0)
    elif method == "holm":
        # Holm-Bonferroni step-down procedure
        sorted_idx = np.argsort(pvalues)
        sorted_pvals = pvalues[sorted_idx]
        corrected_sorted = np.zeros(n)
        for i, p in enumerate(sorted_pvals):
            corrected_sorted[i] = p * (n - i)
        # Enforce monotonicity
        for i in range(1, n):
            corrected_sorted[i] = max(corrected_sorted[i], corrected_sorted[i-1])
        corrected_sorted = np.minimum(corrected_sorted, 1.0)
        # Restore original order
        corrected = np.zeros(n)
        corrected[sorted_idx] = corrected_sorted
    elif method == "fdr_bh":
        # Benjamini-Hochberg FDR correction
        sorted_idx = np.argsort(pvalues)
        sorted_pvals = pvalues[sorted_idx]
        corrected_sorted = np.zeros(n)
        for i, p in enumerate(sorted_pvals):
            corrected_sorted[i] = p * n / (i + 1)
        # Enforce monotonicity (from end to start)
        for i in range(n - 2, -1, -1):
            corrected_sorted[i] = min(corrected_sorted[i], corrected_sorted[i+1])
        corrected_sorted = np.minimum(corrected_sorted, 1.0)
        # Restore original order
        corrected = np.zeros(n)
        corrected[sorted_idx] = corrected_sorted
    else:
        raise ValueError(f"Unknown correction method: {method}")

    significant = corrected < alpha
    return corrected, significant


def format_pvalue(p: float, threshold: float = 0.001) -> str:
    """
    Format p-value for display.

    Parameters
    ----------
    p : float
        P-value to format.
    threshold : float
        Threshold below which to show "< threshold".

    Returns
    -------
    str
        Formatted p-value string.
    """
    if pd.isna(p):
        return ""
    if p < threshold:
        return f"< {threshold}"
    return f"{p:.4f}"


def get_significance_stars(p: float) -> str:
    """
    Convert p-value to significance stars.

    Parameters
    ----------
    p : float
        P-value.

    Returns
    -------
    str
        Significance indicator: '***', '**', '*', or ''.
    """
    if pd.isna(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def format_results_table(
    results: pd.DataFrame,
    estimate_col: str = "estimate",
    se_col: str = "se",
    pvalue_col: str = "pvalue",
    add_ci: bool = True,
    add_stars: bool = True,
    round_digits: int = 4
) -> pd.DataFrame:
    """
    Format statistical results table for display/export.

    Parameters
    ----------
    results : pd.DataFrame
        Raw results with estimates, SEs, p-values.
    estimate_col : str
        Column name for estimates.
    se_col : str
        Column name for standard errors.
    pvalue_col : str
        Column name for p-values.
    add_ci : bool
        If True, add 95% CI columns.
    add_stars : bool
        If True, add significance stars column.
    round_digits : int
        Number of decimal places for rounding.

    Returns
    -------
    pd.DataFrame
        Formatted results table.
    """
    df = results.copy()

    # Round numeric columns
    for col in [estimate_col, se_col]:
        if col in df.columns:
            df[col] = df[col].round(round_digits)

    # Add confidence intervals
    if add_ci and estimate_col in df.columns and se_col in df.columns:
        df["ci_lower"] = (df[estimate_col] - 1.96 * df[se_col]).round(round_digits)
        df["ci_upper"] = (df[estimate_col] + 1.96 * df[se_col]).round(round_digits)

    # Format p-values
    if pvalue_col in df.columns:
        df[f"{pvalue_col}_formatted"] = df[pvalue_col].apply(format_pvalue)

    # Add significance stars
    if add_stars and pvalue_col in df.columns:
        df["sig"] = df[pvalue_col].apply(get_significance_stars)

    return df


def extract_effect_type(coefficient_name: str) -> str:
    """
    Extract effect type from coefficient name.

    Used to categorize GEE/LMM coefficients for forest plots.

    Parameters
    ----------
    coefficient_name : str
        Name of the coefficient (e.g., "treatmentMethylphenidate:2").

    Returns
    -------
    str
        Effect type: 'intercept', 'treatment', 'moderator', 'interaction'.
    """
    coef_lower = coefficient_name.lower()

    if "intercept" in coef_lower:
        return "intercept"
    if ":" in coef_lower:
        # Interaction term (contains both treatment and moderator)
        return "interaction"
    if "treatment" in coef_lower or "methylphenidate" in coef_lower:
        return "treatment"
    # Everything else is a moderator (adhd, depth, kss, etc.)
    return "moderator"


def extract_mental_state_from_coefficient(
    coefficient_name: str,
    index_to_state: Optional[Dict[str, str]] = None
) -> str:
    """
    Extract mental state name from GEE coefficient name.

    GEE coefficients are named like "treatmentMethylphenidate:2" where
    the number corresponds to the mental state index.

    Parameters
    ----------
    coefficient_name : str
        Name of the coefficient.
    index_to_state : Dict[str, str], optional
        Mapping from index to mental state name.
        Default uses standard GEE ordering (on-task as reference).

    Returns
    -------
    str
        Mental state name.
    """
    if index_to_state is None:
        # Standard GEE ordering: on-task is LAST (reference category)
        index_to_state = {
            "1": "about-task",
            "2": "distracted",
            "3": "deliberate",
            "4": "spontaneous",
            "5": "blank"
        }

    if ":" in str(coefficient_name):
        idx = coefficient_name.split(":")[-1]
        return index_to_state.get(idx, idx)
    return str(coefficient_name)


def prepare_forest_plot_data(
    results: pd.DataFrame,
    coefficient_col: str = "coefficient",
    estimate_col: str = "estimate",
    se_col: str = "se",
    pvalue_col: str = "pvalue",
    exclude_intercepts: bool = True
) -> pd.DataFrame:
    """
    Prepare results data for forest plot visualization.

    Parameters
    ----------
    results : pd.DataFrame
        Statistical results with coefficients.
    coefficient_col : str
        Column name for coefficient names.
    estimate_col : str
        Column name for estimates.
    se_col : str
        Column name for standard errors.
    pvalue_col : str
        Column name for p-values.
    exclude_intercepts : bool
        If True, exclude intercept terms.

    Returns
    -------
    pd.DataFrame
        Data ready for forest plot with columns:
        coefficient, estimate, se, ci_lower, ci_upper, pvalue,
        effect_type, mental_state, significant
    """
    df = results.copy()

    # Exclude intercepts if requested
    if exclude_intercepts and coefficient_col in df.columns:
        df = df[~df[coefficient_col].str.lower().str.contains("intercept", na=False)]

    if len(df) == 0:
        return df

    # Add effect type
    if coefficient_col in df.columns:
        df["effect_type"] = df[coefficient_col].apply(extract_effect_type)
        df["mental_state"] = df[coefficient_col].apply(extract_mental_state_from_coefficient)

    # Compute CI
    if estimate_col in df.columns and se_col in df.columns:
        df["ci_lower"] = df[estimate_col] - 1.96 * df[se_col]
        df["ci_upper"] = df[estimate_col] + 1.96 * df[se_col]

    # Add significance flag
    if pvalue_col in df.columns:
        df["significant"] = df[pvalue_col] < CORRECTION_ALPHA

    return df


# =============================================================================
# LMM FITTING — shared helpers for LMM analysis scripts (05, 06, 12)
# =============================================================================


def _classify_lmm_coefficient(name: str) -> str:
    """Map a statsmodels LMM coefficient name to an effect-type label."""
    c = name.lower()
    if "intercept" in c or "group var" in c:
        return "intercept"
    if ":" in c:
        return "interaction"
    if "task" in c and "mental_state" not in c:
        return "task"
    if "treatment" in c:
        return "treatment"
    if "probe_response" in c or "mental_state" in c:
        return "mental_state"
    return "moderator"


def fit_lmm_full(
    df: pd.DataFrame,
    measure: str,
    formula: str,
    model_name: str,
    lmm_config: Dict,
    use_reml: bool = False,
) -> Tuple[pd.DataFrame, object]:
    """
    Fit a single Linear Mixed Model and return coefficients + fitted result.

    Parameters
    ----------
    df : pd.DataFrame
        Trial-level data with ``probe_response``, ``treatment``, ``task``,
        and the measure column.
    measure : str
        Column name of the dependent variable (before normalization).
    formula : str
        Model formula with ``{measure}`` placeholder,
        e.g. ``"{measure}_norm ~ treatment + task"``.
    model_name : str
        Identifier for this model step, e.g. ``"M1_additive"``.
    lmm_config : dict
        Analysis-specific LMM configuration dict (from ``config.yaml``).
        Recognised keys: ``random_effects``, ``groups``, ``optimizer``
        (or ``method``), ``normalize``, ``key_mental_states``.
        ``key_mental_states`` is required — it is the list of probe_response
        values to retain for analysis. Each pipeline passes its own list
        (decoupled from behavioral ``KEY_MENTAL_STATES``).
    use_reml : bool
        Use ML when False (default) so log-likelihoods are valid for LRT.

    Returns
    -------
    Tuple[pd.DataFrame, object]
        ``(coef_df, fitted_result)``.  ``coef_df`` is empty if fewer than
        20 valid observations remain after filtering; ``fitted_result`` is
        the raw statsmodels ``MixedLMResults``.
    """
    import statsmodels.formula.api as smf
    from scipy.stats import zscore as scipy_zscore

    key_mental_states = lmm_config["key_mental_states"]

    random_effects = lmm_config.get("random_effects", "~1")
    groups_var = lmm_config.get("groups", "ID")
    fit_method = lmm_config.get(
        "optimizer", lmm_config.get("method", "powell")
    )
    normalize = lmm_config.get("normalize", False)

    # normalize_groups: columns to group by when computing the within-group
    # z-score.  Defaults to ["ID"] (within-subject), but analyses with strong
    # between-condition baselines (e.g. gaze position across two SART tasks
    # with different stimulus modalities) should use ["ID", "task"] to avoid
    # inflating the within-subject SD with task-level mean differences that
    # the LMM task covariate must then absorb.  A list or a single string are
    # both accepted; the choice does NOT affect any other analysis pipeline
    # (backward-compatible addition).
    raw_norm_groups = lmm_config.get("normalize_groups", ["ID"])
    normalize_groups: list = (
        [raw_norm_groups] if isinstance(raw_norm_groups, str)
        else list(raw_norm_groups)
    )

    analysis_df = df[df["probe_response"].isin(key_mental_states)].copy()
    analysis_df = analysis_df.dropna(
        subset=[measure, "treatment", "task"]
    ).copy()

    # Set on-task as reference category for mental_state contrasts
    other_states = [s for s in key_mental_states if s != "on-task"]
    analysis_df["mental_state"] = pd.Categorical(
        analysis_df["probe_response"],
        categories=["on-task"] + other_states,
    )

    # Set Placebo as reference for treatment contrasts (project-wide convention).
    # Aligns Behavior LMMs with EEG / Pupil / Gaze so the sign of the treatment
    # beta means the same thing across modalities (positive = MPH > Placebo).
    other_treatments = [
        t for t in analysis_df["treatment"].dropna().unique()
        if t != "Placebo"
    ]
    analysis_df["treatment"] = pd.Categorical(
        analysis_df["treatment"],
        categories=["Placebo"] + sorted(other_treatments),
    )

    if len(analysis_df) < 20:
        return pd.DataFrame(), None

    # Normalization of the dependent variable before LMM fitting.
    # "global"  → z-score across all subjects at once; preserves between-subject
    #             variance so the random intercept has signal to absorb.
    # True      → within-group z-score (groups given by normalize_groups).
    #             WARNING: within-subject z-scoring removes between-subject
    #             variance and causes the random intercept to hit the boundary
    #             of the parameter space (variance → 0).
    # False     → no normalisation; raw values enter the model.
    if normalize == "global":
        analysis_df[f"{measure}_norm"] = scipy_zscore(
            analysis_df[measure], nan_policy="omit"
        )
        zero_var_mask = analysis_df[f"{measure}_norm"].isna()
        if zero_var_mask.any():
            dropped = sorted(analysis_df.loc[zero_var_mask, "ID"].unique().tolist())
            print(
                f"      [{model_name}|{measure}] global z-score: constant column "
                f"dropped {len(dropped)} subject(s): {dropped}"
            )
        analysis_df = analysis_df.dropna(subset=[f"{measure}_norm"]).copy()
        if len(analysis_df) < 20:
            return pd.DataFrame(), None
    elif normalize:
        # Within-group z-score.  Group columns are given by normalize_groups
        # (default ["ID"] = per-subject; gaze analyses use ["ID", "task"] to
        # prevent task-level baseline differences from inflating the denominator).
        analysis_df[f"{measure}_norm"] = (
            analysis_df.groupby(normalize_groups)[measure]
            .transform(lambda x: scipy_zscore(x, nan_policy="omit"))
        )
        # Groups with zero variance produce all-NaN z-scores; log and drop.
        zero_var_mask = analysis_df[f"{measure}_norm"].isna()
        if zero_var_mask.any():
            dropped = sorted(analysis_df.loc[zero_var_mask, "ID"].unique().tolist())
            print(
                f"      [{model_name}|{measure}] zero-variance z-score "
                f"dropped {len(dropped)} subject(s): {dropped}"
            )
        analysis_df = analysis_df.dropna(subset=[f"{measure}_norm"]).copy()
        if len(analysis_df) < 20:
            return pd.DataFrame(), None
    else:
        analysis_df[f"{measure}_norm"] = analysis_df[measure]

    analysis_df["ID"] = analysis_df["ID"].astype(str)
    analysis_df = analysis_df.reset_index(drop=True)

    formula_str = formula.format(measure=measure)
    model = smf.mixedlm(
        formula_str, analysis_df,
        groups=analysis_df[groups_var], re_formula=random_effects,
    )
    # Rank-deficient design matrices (empty cells in interaction models) cause
    # np.linalg.solve to raise LinAlgError deep inside the optimizer. Surface
    # the skip loudly so it is visible in the LRT table / logs rather than
    # silently appearing as a missing model step.
    rank = int(np.linalg.matrix_rank(model.exog))
    ncols = int(model.exog.shape[1])
    if rank < ncols:
        print(
            f"      [{model_name}|{measure}] rank-deficient design "
            f"(rank={rank} < ncols={ncols}); skipped."
        )
        return pd.DataFrame(), None
    res = model.fit(method=fit_method, reml=use_reml)

    rows = [
        {
            "model": model_name,
            "measure": measure,
            "coefficient": name,
            "estimate": res.params[name],
            "se": res.bse.get(name, np.nan),
            "pvalue": res.pvalues.get(name, np.nan),
            "tvalue": res.tvalues.get(name, np.nan),
            "effect_type": _classify_lmm_coefficient(name),
        }
        for name in res.params.index
    ]

    return pd.DataFrame(rows), res


def compute_lrt(model_null: object, model_alt: object) -> Dict:
    """
    Compute a Likelihood Ratio Test between two nested ML-fitted models.

    Both models must have been fitted with ``reml=False`` (ML, not REML)
    so that log-likelihoods are comparable.

    Parameters
    ----------
    model_null : MixedLMResults
        Simpler (restricted) model.
    model_alt : MixedLMResults
        More complex (alternative) model.

    Returns
    -------
    dict
        Keys: ``chi2``, ``df``, ``pvalue``, ``ll_null``, ``ll_alt``.
    """
    from scipy.stats import chi2 as chi2_dist

    if model_null is None or model_alt is None:
        return {
            "chi2": np.nan, "df": np.nan, "pvalue": np.nan,
            "ll_null": np.nan, "ll_alt": np.nan,
        }

    ll_null = model_null.llf
    ll_alt = model_alt.llf
    lr_stat = 2 * (ll_alt - ll_null)
    df_diff = model_alt.df_modelwc - model_null.df_modelwc

    if df_diff <= 0:
        return {
            "chi2": np.nan, "df": 0, "pvalue": np.nan,
            "ll_null": ll_null, "ll_alt": ll_alt,
        }

    pvalue = 1 - chi2_dist.cdf(lr_stat, df_diff)
    return {
        "chi2": lr_stat, "df": df_diff, "pvalue": pvalue,
        "ll_null": ll_null, "ll_alt": ll_alt,
    }


def run_stepped_lmm(
    markers: pd.DataFrame,
    measure: str,
    lmm_config: Dict,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Fit M0 → M1 → M2 stepped Linear Mixed Models with LRT comparisons.

    Models
    ------
    M0_treatment : ``measure_norm ~ treatment + task``
    M0_mindstate : ``measure_norm ~ mental_state + task`` (optional, exploratory)
    M1_additive  : ``measure_norm ~ treatment + mental_state + task``
    M2_interaction : ``measure_norm ~ treatment * mental_state + task``

    Comparisons
    -----------
    LRT (nested):
        M0_treatment → M1_additive    : mental-state main effect    (label "M1_vs_M0")
        M0_mindstate → M1_additive    : treatment main effect       (label "M1_vs_M0_mindstate", exploratory)
        M1_additive  → M2_interaction : treatment × mental_state    (label "M2_vs_M1")
    AIC / BIC (non-nested, exploratory):
        M0_treatment vs M0_mindstate  : which baseline explains more?

    FDR-BH correction is applied within each model, excluding the intercept
    from the correction family (it is not a substantive hypothesis test).
    All models are fitted with ML (not REML) so LRTs are valid.

    Parameters
    ----------
    markers : pd.DataFrame
        Probe-level data with behavioural markers.
    measure : str
        Column name of the dependent variable.
    lmm_config : dict
        Analysis-specific LMM config dict from ``config.yaml``
        (e.g. ``LMM_RT_MARKERS``).

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        ``(all_results, model_comparison_lrt)`` — all_results contains
        stacked coefficients for M0, M1, M2; model_comparison_lrt contains
        LRT statistics for M1-vs-M0 and M2-vs-M1.
    """
    from statsmodels.stats.multitest import multipletests

    # Stepped formulas come from the pipeline's YAML (lmm_config["stepped_formulas"]).
    # Required — no hardcoded defaults (CLAUDE.md §4: YAML-driven).
    stepped_formulas = [
        (item["formula"], item["name"]) for item in lmm_config["stepped_formulas"]
    ]

    results = []
    fitted_models: Dict[str, object] = {}

    for formula, model_name in stepped_formulas:
        print(f"    {model_name}: {formula.format(measure=measure)}")
        res_df, fitted = fit_lmm_full(
            markers, measure, formula, model_name, lmm_config, use_reml=False,
        )
        if len(res_df) > 0:
            results.append(res_df)
            fitted_models[model_name] = fitted

    if not results:
        return pd.DataFrame(), pd.DataFrame()

    all_res = pd.concat(results, ignore_index=True)
    all_res["pvalue_corrected"] = np.nan

    # FDR within each model — intercept excluded from the correction family
    correction = lmm_config.get("correction_method", CORRECTION_METHOD)
    for model_name in all_res["model"].unique():
        is_model = all_res["model"] == model_name
        not_intercept = all_res["effect_type"] != "intercept"
        testable = is_model & not_intercept
        pvals = all_res.loc[testable, "pvalue"].values
        valid_mask = ~np.isnan(pvals)
        if valid_mask.sum() > 0:
            _, corrected, _, _ = multipletests(
                pvals[valid_mask], method=correction
            )
            corrected_full = np.full(len(pvals), np.nan)
            corrected_full[valid_mask] = corrected
            all_res.loc[testable, "pvalue_corrected"] = corrected_full

    all_res["significant"] = all_res["pvalue"] < CORRECTION_ALPHA
    all_res["significant_corrected"] = (
        all_res["pvalue_corrected"].fillna(1.0) < CORRECTION_ALPHA
    )
    all_res["ci_lower"] = all_res["estimate"] - 1.96 * all_res["se"]
    all_res["ci_upper"] = all_res["estimate"] + 1.96 * all_res["se"]

    # Likelihood Ratio Tests for model comparison.
    # If the config supplies a ``lrt_pairs`` key, use those (allows sub-pipelines
    # with non-standard model names, e.g. confidence sensitivity).
    # Otherwise fall back to the canonical three-pair default.
    if "lrt_pairs" in lmm_config:
        lrt_pairs = [
            (
                p["null"], p["alt"],
                p["label"], p["description"],
                p.get("exploratory", True),
            )
            for p in lmm_config["lrt_pairs"]
        ]
    else:
        lrt_pairs = [
            (
                "M0_treatment", "M1_additive",
                "M1_vs_M0", "Mental state main effect",
                False,
            ),
            (
                "M0_mindstate", "M1_additive",
                "M1_vs_M0_mindstate", "Treatment main effect (over mental_state baseline)",
                True,
            ),
            (
                "M1_additive", "M2_interaction",
                "M2_vs_M1", "Treatment × Mental state interaction",
                False,
            ),
        ]
    lrt_comparisons = []

    def _aic_bic(fitted) -> Tuple[float, float]:
        """Return (AIC, BIC) for a statsmodels MixedLMResults; NaN if missing."""
        aic = getattr(fitted, "aic", np.nan)
        bic = getattr(fitted, "bic", np.nan)
        return (
            aic if aic is not None else np.nan,
            bic if bic is not None else np.nan,
        )

    for null_nm, alt_nm, comp_nm, description, is_exploratory in lrt_pairs:
        if null_nm in fitted_models and alt_nm in fitted_models:
            lrt = compute_lrt(fitted_models[null_nm], fitted_models[alt_nm])
            aic_null, bic_null = _aic_bic(fitted_models[null_nm])
            aic_alt, bic_alt = _aic_bic(fitted_models[alt_nm])
            lrt.update({
                "measure": measure,
                "comparison": comp_nm,
                "description": description,
                "null_model": null_nm,
                "alt_model": alt_nm,
                "aic_null": aic_null,
                "aic_alt": aic_alt,
                "bic_null": bic_null,
                "bic_alt": bic_alt,
                "delta_aic": aic_alt - aic_null,
                "delta_bic": bic_alt - bic_null,
                "exploratory": is_exploratory,
                "skipped_reason": "",
                "significant": (
                    lrt["pvalue"] < CORRECTION_ALPHA
                    if pd.notna(lrt["pvalue"]) else False
                ),
            })
            lrt_comparisons.append(lrt)
        else:
            # Surface skipped LRT so rank-deficient / insufficient-data models
            # are visible in the comparison table instead of silently missing.
            missing = [m for m in (null_nm, alt_nm) if m not in fitted_models]
            lrt_comparisons.append({
                "measure": measure,
                "comparison": comp_nm,
                "description": description,
                "null_model": null_nm,
                "alt_model": alt_nm,
                "chi2": np.nan,
                "df": np.nan,
                "pvalue": np.nan,
                "ll_null": np.nan,
                "ll_alt": np.nan,
                "aic_null": np.nan,
                "aic_alt": np.nan,
                "bic_null": np.nan,
                "bic_alt": np.nan,
                "delta_aic": np.nan,
                "delta_bic": np.nan,
                "exploratory": is_exploratory,
                "skipped_reason": f"model(s) not fitted: {missing}",
                "significant": False,
            })

    # Non-nested AIC/BIC comparison between the two M0 baselines (exploratory).
    # Reported as ΔAIC/ΔBIC (alt - null); negative ΔAIC means M0_mindstate fits
    # better than M0_treatment. No LRT here — the two models are not nested.
    winner_aic = winner_bic = ""
    if "M0_treatment" in fitted_models and "M0_mindstate" in fitted_models:
        aic_tx, bic_tx = _aic_bic(fitted_models["M0_treatment"])
        aic_ms, bic_ms = _aic_bic(fitted_models["M0_mindstate"])
        d_aic_m0 = aic_ms - aic_tx
        d_bic_m0 = bic_ms - bic_tx

        # Descriptive winner — NOT a test. ΔAIC|ΔBIC < -2 ⇒ mindstate clearly
        # better, > 2 ⇒ treatment clearly better, otherwise "tie" (rule of
        # thumb from Burnham & Anderson 2002).  Used downstream only for
        # visual highlighting / reporting; the confirmatory chains
        # (M0_treatment→M1, M0_mindstate→M1) stay symmetric and unbiased.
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

        lrt_comparisons.append({
            "measure": measure,
            "comparison": "M0_mindstate_vs_M0_treatment",
            "description": "AIC/BIC comparison (non-nested, exploratory)",
            "null_model": "M0_treatment",
            "alt_model": "M0_mindstate",
            "chi2": np.nan,
            "df": np.nan,
            "pvalue": np.nan,
            "ll_null": fitted_models["M0_treatment"].llf,
            "ll_alt": fitted_models["M0_mindstate"].llf,
            "aic_null": aic_tx,
            "aic_alt": aic_ms,
            "bic_null": bic_tx,
            "bic_alt": bic_ms,
            "delta_aic": d_aic_m0,
            "delta_bic": d_bic_m0,
            "exploratory": True,
            "skipped_reason": "",
            "significant": False,
        })

    model_comparison = (
        pd.DataFrame(lrt_comparisons) if lrt_comparisons else pd.DataFrame()
    )
    # Stamp the descriptive M0 winner on every row so downstream consumers
    # (plotting, reporting) can pick it up without re-filtering.
    if not model_comparison.empty:
        model_comparison["winner_M0_aic"] = winner_aic
        model_comparison["winner_M0_bic"] = winner_bic
    return all_res, model_comparison


# =============================================================================
# GEE OUTPUT NORMALISATION — shared helpers for GEE plotting pipelines
# =============================================================================

# Non-canonical M0 model names produced by R GEE scripts for moderator-only
# baselines.  These are dropped during normalisation because the canonical
# stepped chain is M0_treatment → M1_additive → M2_interaction.
_NON_CANONICAL_M0_MODELS = frozenset({
    "M0_sleep_only", "M0_kss_only", "M0_sleep_hours_only",
    "M0_depth_only", "M0_adhd_only", "M0_moderator_only",
    # R scripts sometimes name the treatment-only baseline M0_treatment_only
    "M0_treatment_only",
})


def _classify_gee_coefficient(coefficient: str) -> str:
    """Classify a GEE coefficient string into a canonical effect-type label.

    Mirrors ``classify_effect_type_lmm`` from ``utils/plotting.py``
    without importing it to avoid circular dependencies.

    Parameters
    ----------
    coefficient : str
        Raw coefficient name from R multgee output.

    Returns
    -------
    str
        One of: ``'intercept'``, ``'treatment'``, ``'moderator'``,
        ``'interaction'``, ``'mental_state'``, ``'task'``.
    """
    c = coefficient.lower()

    # R GEE intercepts are named "beta10", "beta20", … or plain "Intercept"
    if "intercept" in c or re.match(r"^beta\d+$", c):
        return "intercept"

    parts = coefficient.split(":")
    # "predictorName:N" where N is a single digit 1–5 (mental state index)
    if len(parts) == 2 and re.fullmatch(r"[1-5]", parts[-1].strip()):
        prefix = parts[0].lower()
        if "treatment" in prefix:
            return "treatment"
        if "task" in prefix:
            return "task"
        return "moderator"

    # Three or more segments → true interaction term
    if ":" in coefficient:
        return "interaction"

    if "task" in c and "mental_state" not in c:
        return "task"
    if "treatment" in c:
        return "treatment"
    if "probe_response" in c or "mental_state" in c:
        return "mental_state"
    return "moderator"


def normalize_gee_results(
    df: pd.DataFrame,
    reclassify_effect_type: bool = False,
    keep_moderator_baseline: bool = False,
    moderator_baseline_rename: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """Normalise R GEE coefficient output to canonical forest-plot schema.

    Steps performed:

    1. Rename ``"M0_treatment_only"`` → ``"M0_treatment"`` and short names
       ``"M0"`` / ``"M1"`` / ``"M2"`` to their canonical long forms.
    2. Handle moderator-only baselines (e.g. ``"M0_sleep_only"``):
       - *keep_moderator_baseline=False* (default): drop these rows.
       - *keep_moderator_baseline=True*: rename them using
         *moderator_baseline_rename* (if provided) or the default strip
         of the ``_only`` suffix (e.g. ``"M0_sleep_only"`` → ``"M0_sleep"``).
    3. Normalise ``effect_type``.
    4. Apply within-model FDR-BH correction if ``pvalue_corrected`` is
       absent.
    5. Compute 95 % CIs if ``ci_lower`` / ``ci_upper`` are absent.

    Parameters
    ----------
    df : pd.DataFrame
        Raw coefficient table from R.
    reclassify_effect_type : bool
        Reclassify every row's ``effect_type`` from the coefficient name.
        Use ``True`` for pipeline 08 (modality) which mislabels main
        effects as ``"interaction"``.
    keep_moderator_baseline : bool
        When True, keep moderator-only M0 models (renamed to canonical
        short form) instead of dropping them.  Use for pipeline 09 where
        the sleep/KSS-only baseline is a meaningful additional panel.
    moderator_baseline_rename : dict, optional
        Custom rename map applied when *keep_moderator_baseline* is True.
        E.g. ``{"M0_sleep_only": "M0_kss"}`` for the KSS sub-analysis.
        When None, the default rule strips ``"_only"`` from each name.

    Returns
    -------
    pd.DataFrame
        Normalised table with canonical columns for
        ``create_stepped_forest_plot``.
    """
    from statsmodels.stats.multitest import multipletests

    result = df.copy()

    # 1. Canonicalise M0 model name variants
    result["model"] = result["model"].replace(
        "M0_treatment_only", "M0_treatment"
    )
    # Short names produced by some R scripts ("M0", "M1", "M2")
    result["model"] = result["model"].replace({
        "M0": "M0_treatment",
        "M1": "M1_additive",
        "M2": "M2_interaction",
    })

    # Handle moderator-only baseline models
    if keep_moderator_baseline:
        # Rename to short canonical names instead of dropping
        if moderator_baseline_rename is not None:
            rename_map = moderator_baseline_rename
        else:
            # Default: strip "_only" suffix (e.g. M0_kss_only → M0_kss)
            rename_map = {k: k.replace("_only", "")
                          for k in _NON_CANONICAL_M0_MODELS}
        result["model"] = result["model"].replace(rename_map)
    else:
        result = result[
            ~result["model"].isin(_NON_CANONICAL_M0_MODELS)
        ].copy()

    # 2. Classify or normalise effect_type
    if reclassify_effect_type:
        result["effect_type"] = result["coefficient"].apply(
            _classify_gee_coefficient
        )
    elif "effect_type" in result.columns:
        # Rename domain-specific labels (kss, sleep_hours, …) → "moderator"
        _canonical = {
            "intercept", "treatment", "moderator",
            "interaction", "mental_state", "task",
        }
        result["effect_type"] = result["effect_type"].apply(
            lambda t: t if t in _canonical else "moderator"
        )

    # 3. Within-model FDR correction when pvalue_corrected is absent
    if (
        "pvalue_corrected" not in result.columns
        and "pvalue" in result.columns
    ):
        result["pvalue_corrected"] = np.nan
        for model_name in result["model"].unique():
            is_model = result["model"] == model_name
            if "effect_type" in result.columns:
                testable = is_model & (
                    result["effect_type"] != "intercept"
                )
            else:
                testable = is_model
            pvals = result.loc[testable, "pvalue"].values.astype(float)
            valid = ~np.isnan(pvals)
            if valid.sum() > 0:
                _, corrected, _, _ = multipletests(
                    pvals[valid], method=CORRECTION_METHOD
                )
                corrected_full = np.full(len(pvals), np.nan)
                corrected_full[valid] = corrected
                result.loc[testable, "pvalue_corrected"] = corrected_full

    # 4. Compute CIs if absent
    if (
        "ci_lower" not in result.columns
        and {"estimate", "se"}.issubset(result.columns)
    ):
        result["ci_lower"] = result["estimate"] - 1.96 * result["se"]
        result["ci_upper"] = result["estimate"] + 1.96 * result["se"]

    return result


def normalize_gee_model_comparison(
    df: pd.DataFrame,
    model_rename: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """Map R GEE model-comparison table to canonical LRT schema.

    Column aliases handled:

    * ``chi_squared`` or ``wald_chi_sq`` → ``chi2``
    * ``p_value`` → ``pvalue``

    Comparison strings are canonicalised using the ``null_model`` and
    ``alt_model`` columns when present.  Adds ``ll_null`` / ``ll_alt``
    as NaN (GEE does not produce log-likelihoods).  The ``null_model``
    column is preserved in the output to allow
    ``create_stepped_forest_plot`` to match LRT rows to specific panels
    dynamically (see ``model_order`` parameter).

    Parameters
    ----------
    df : pd.DataFrame
        Model-comparison table from R GEE output.
    model_rename : dict, optional
        Mapping of raw model names to canonical display names applied to
        ``null_model`` and ``alt_model`` columns before processing
        (e.g. ``{"M0_sleep_only": "M0_kss",
        "M0_treatment_only": "M0_treatment"}``).  Must match the
        ``moderator_baseline_rename`` passed to ``normalize_gee_results``
        so that model names align with ``model_order`` in the forest plot.

    Returns
    -------
    pd.DataFrame
        Normalised table accepted by ``create_stepped_forest_plot``
        (``lrt_results`` parameter).  Contains ``null_model`` column for
        dynamic per-panel LRT lookup when forest plot has extra M0 panels.
    """
    result = df.copy()

    # Rename chi2 and pvalue columns
    rename_map: Dict[str, str] = {}
    if "chi_squared" in result.columns:
        rename_map["chi_squared"] = "chi2"
    elif "wald_chi_sq" in result.columns:
        rename_map["wald_chi_sq"] = "chi2"
    if "p_value" in result.columns:
        rename_map["p_value"] = "pvalue"
    if rename_map:
        result = result.rename(columns=rename_map)

    # Add LL columns as NaN (GEE does not compute log-likelihood)
    result["ll_null"] = np.nan
    result["ll_alt"] = np.nan

    # Apply caller-supplied rename to null_model / alt_model so that
    # moderator-baseline names (M0_sleep_only, M0_treatment_only …) are
    # replaced with the same canonical display names used in model_order.
    implicit_rename = {"M0_treatment_only": "M0_treatment"}
    full_rename = {**implicit_rename, **(model_rename or {})}
    if "null_model" in result.columns:
        result["null_model"] = result["null_model"].replace(full_rename)
    if "alt_model" in result.columns:
        result["alt_model"] = result["alt_model"].replace(full_rename)

    # Canonicalise comparison strings
    if "null_model" in result.columns and "alt_model" in result.columns:
        def _map_comparison(row: pd.Series) -> str:
            null = str(row.get("null_model", ""))
            alt = str(row.get("alt_model", ""))
            if null == "M0_treatment" and alt == "M1_additive":
                return "M1_vs_M0"
            if null == "M1_additive" and alt == "M2_interaction":
                return "M2_vs_M1"
            # Generic key — used for dynamic null_model lookup in forest plot
            return f"{null}_vs_{alt}"
        result["comparison"] = result.apply(_map_comparison, axis=1)
    else:
        # Pattern-based fallback for R scripts that omit null_model/alt_model
        # (e.g. pipeline 02 with strings like "M0 vs M1 (Prediction Addition)")
        def _map_comparison_string(comp: str) -> Optional[str]:
            if not isinstance(comp, str):
                return None
            # Already canonical — no remapping needed
            if comp in ("M1_vs_M0", "M2_vs_M1"):
                return comp
            c = comp.upper()
            if re.search(r"M0\s+VS\s+M1", c):
                return "M1_vs_M0"
            if re.search(r"M1\s+VS\s+M2", c):
                return "M2_vs_M1"
            return None
        result["comparison"] = result["comparison"].apply(_map_comparison_string)

    # Drop rows with no comparison key (only occurs in pattern-based path)
    result = result[result["comparison"].notna()].copy()

    return result


def compute_effect_size_cohens_d(
    group1: np.ndarray,
    group2: np.ndarray,
    pooled: bool = True
) -> float:
    """
    Compute Cohen's d effect size.

    Parameters
    ----------
    group1 : array-like
        Values for group 1.
    group2 : array-like
        Values for group 2.
    pooled : bool
        If True, use pooled standard deviation.

    Returns
    -------
    float
        Cohen's d effect size.
    """
    g1 = np.asarray(group1)
    g2 = np.asarray(group2)

    n1, n2 = len(g1), len(g2)
    mean1, mean2 = np.mean(g1), np.mean(g2)
    var1, var2 = np.var(g1, ddof=1), np.var(g2, ddof=1)

    if pooled:
        pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
        d = (mean1 - mean2) / pooled_std
    else:
        d = (mean1 - mean2) / np.sqrt((var1 + var2) / 2)

    return d


# =============================================================================
# CONFIDENCE SENSITIVITY SUB-PIPELINE
# =============================================================================


def run_confidence_sensitivity_pipeline(
    markers_with_conf: pd.DataFrame,
    measures: List[str],
    lmm_conf_config: Dict,
    stats_dir: str,
    figures_dir: str,
    tag: str = "",
) -> None:
    """
    Run the confidence sensitivity LMM sub-pipeline for a list of measures.

    This is an **exploratory** sub-pipeline that tests whether introspective
    reliability (confidence) moderates the mental-state → DV relationship.
    The key question: "does a state reported with high confidence predict
    stronger behavioral changes than the same state reported with low confidence?"

    Chain fitted:
    - M1_additive      : ``treatment + mental_state + task``  (same as main)
    - M2_conf_main     : ``+ confidence_z``  (main effect — overall level shift)
    - M3_conf_x_state  : ``+ mental_state * confidence_z``  (conf moderates state)
    - M4_triple        : ``treatment * mental_state * confidence_z``  (3-way: does
                          treatment moderate the conf×state relationship?)

    Key LRTs — M3 vs M2: conf×state; M4 vs M3: treatment×state×conf triple.

    Outputs are written to ``stats_dir/confidence_sensitivity{tag}/`` and
    ``figures_dir/confidence_sensitivity{tag}/`` so they are completely
    isolated from the primary analysis outputs.

    Parameters
    ----------
    markers_with_conf : pd.DataFrame
        Probe-level markers DataFrame that already has a ``confidence_z`` column
        (produced by ``merge_confidence_into_markers``).
    measures : List[str]
        Dependent-variable column names to iterate over (e.g. ``["RT_mean", "RTCV"]``).
    lmm_conf_config : Dict
        LMM config dict whose ``stepped_formulas`` include ``confidence_z``
        (e.g. ``LMM_RT_MARKERS_CONF_SENS`` from ``utils/config.py``).
        All other LMM parameters (normalisation, optimizer, etc.) are inherited
        from the main analysis config so that the only difference is the extra
        covariate.
    stats_dir : str
        Parent stats directory of the calling analysis (e.g. ``STATS_DIR``).
    figures_dir : str
        Parent figures directory of the calling analysis (e.g. ``FIGURES_DIR``).
    tag : str
        Optional suffix appended to the sub-directory names, used by 12_vtc_analysis
        to distinguish ``_full_segment`` vs ``_window`` branches.
    """
    import os
    import matplotlib.pyplot as plt
    from .plotting import create_stepped_forest_plot, save_figure

    if not lmm_conf_config.get("stepped_formulas"):
        print("  [confidence sensitivity] No stepped_formulas configured — skipping")
        return

    sens_stats = os.path.join(stats_dir, f"confidence_sensitivity{tag}")
    sens_figs = os.path.join(figures_dir, f"confidence_sensitivity{tag}")
    os.makedirs(sens_stats, exist_ok=True)
    os.makedirs(sens_figs, exist_ok=True)

    print(f"\n  {'─' * 56}")
    print(f"  CONFIDENCE × MENTAL-STATE SUB-PIPELINE{' [' + tag.strip('_') + ']' if tag else ''}")
    print(f"  (exploratory — does confidence moderate the state → DV effect?)")
    print(f"  {'─' * 56}")

    # Wire the LRT pairs that match the confidence sensitivity model names.
    # M2_conf_vs_M1         : does confidence add as a main effect?
    # M3_conf_x_state_vs_M2 : does confidence interact with mental state?
    # M4_triple_vs_M3       : does treatment moderate confidence×state? (3-way)
    _conf_lrt_pairs = [
        {
            "null": "M1_additive",
            "alt": "M2_conf_main",
            "label": "M2_conf_vs_M1",
            "description": "Confidence main effect (over mental-state baseline)",
            "exploratory": True,
        },
        {
            "null": "M2_conf_main",
            "alt": "M3_conf_x_state",
            "label": "M3_conf_x_state_vs_M2",
            "description": "Confidence × mental-state interaction",
            "exploratory": True,
        },
        {
            "null": "M3_conf_x_state",
            "alt": "M4_triple",
            "label": "M4_triple_vs_M3",
            "description": "Treatment × mental-state × confidence triple interaction",
            "exploratory": True,
        },
    ]
    _active_config = {**lmm_conf_config, "lrt_pairs": _conf_lrt_pairs}

    all_results: List[pd.DataFrame] = []
    all_comparisons: List[pd.DataFrame] = []

    for measure in measures:
        if measure not in markers_with_conf.columns:
            print(f"    [confidence sensitivity] {measure} not in DataFrame — skipped")
            continue
        print(f"    Fitting confidence × state LMMs for {measure}...")
        results, comparison = run_stepped_lmm(markers_with_conf, measure, _active_config)
        if len(results) > 0:
            all_results.append(results)
            comparison["measure"] = measure
            all_comparisons.append(comparison)

    if not all_results:
        print("  [confidence sensitivity] No models converged — nothing saved")
        return

    combined = pd.concat(all_results, ignore_index=True)
    combined["exploratory"] = True
    combined.to_csv(os.path.join(sens_stats, "lmm_stepped_results.csv"), index=False)

    comp_df = pd.DataFrame()
    if all_comparisons:
        comp_df = pd.concat(all_comparisons, ignore_index=True)
        comp_df.to_csv(os.path.join(sens_stats, "model_comparison_lrt.csv"), index=False)

    _model_order = [entry["name"] for entry in lmm_conf_config.get("stepped_formulas", [])]

    for measure in measures:
        m_results = combined[combined["measure"] == measure]
        if m_results.empty:
            continue
        m_lrt = comp_df[comp_df["measure"] == measure] if not comp_df.empty else None
        fig = create_stepped_forest_plot(
            m_results,
            f"Confidence × Mental State — {measure}",
            lrt_results=m_lrt if (m_lrt is not None and not m_lrt.empty) else None,
            model_order=_model_order,
        )
        if fig is not None:
            save_figure(fig, os.path.join(sens_figs, f"forest_{measure}_conf_sensitivity"))
            plt.close(fig)

    print(f"  [confidence sensitivity] Results → {sens_stats}")
