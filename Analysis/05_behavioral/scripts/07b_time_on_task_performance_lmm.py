#!/usr/bin/env python3
"""
07b - Time-on-Task Performance LMM
=====================================

Exploratory analysis testing how each time-on-task metric (sart_order,
time_on_task, time_on_sart) modulates performance markers (RTCV,
commission_rate, omission_rate, prop_out_zone),
controlling for treatment and task modality.

EXPLORATORY — not preregistered.

Stepped LMM per (measure × time_predictor):
    M0: measure ~ treatment + task + (1|ID)
    M1: measure ~ treatment + time_predictor + task + (1|ID)
    M2: measure ~ treatment × time_predictor + task + (1|ID)

Continuous predictors (time_on_task, time_on_sart) are z-scored globally.
RTCV is z-scored globally; rate metrics are kept on their natural [0,1] scale.

Outputs per measure × time_predictor:
    stats/{measure}/{time_predictor}/all_coefficients.csv
    stats/{measure}/{time_predictor}/model_comparison.csv
    stats/{measure}/{time_predictor}/model_summaries.txt

Shared figure outputs:
    figures/forest_{measure}_{time_predictor}_stepped.png/.svg
    figures/raincloud_{measure}_treatment.png/.svg   (generated once per measure)

Companion: 07_time_on_task_analysis.py / .R — GEE with mental state as DV.
"""

import os
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory
import statsmodels.formula.api as smf
from scipy.stats import chi2 as chi2_dist, zscore as scipy_zscore
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils import (
    REPO_ROOT, TREATMENT_PALETTE, DPI,
    TIME_ON_TASK_FIGURES_DIR, TIME_ON_TASK_STATS_DIR,
    CORRECTION_ALPHA, STATISTICS_CONFIG,
    ERROR_MARKERS_STATS_DIR, ERROR_MARKERS_CONFIRMATORY_WINDOW,
    PROBE_RESPONSE_ORDER, KEY_MENTAL_STATES, COLORS,
    create_stepped_forest_plot, create_raincloud_plot, save_figure,
    classify_effect_type_lmm,
    normalize_gee_results, normalize_gee_model_comparison,
)
from utils.plotting import (
    ABOUT_TASK_COLOR,
    create_combined_time_on_task_plot, create_combined_block_x_time_gee_plot,
)

warnings.filterwarnings("ignore")

# =============================================================================
# CONFIGURATION — all from config.yaml via STATISTICS_CONFIG
# =============================================================================

ANALYSIS_NAME = "Time-on-Task Performance LMM (Exploratory)"

_cfg = STATISTICS_CONFIG["time_on_task_performance_lmm"]

FIGURES_DIR: str = TIME_ON_TASK_FIGURES_DIR
PERFORMANCE_FIGURES_DIR: str = os.path.join(TIME_ON_TASK_FIGURES_DIR, "performance")
STATS_DIR: str = TIME_ON_TASK_STATS_DIR
DATA_PATH: str = os.path.join(REPO_ROOT, _cfg["data_path"])

MEASURES: List[Dict] = _cfg["measures"]
TIME_PREDICTORS: List[Dict] = _cfg["time_predictors"]

METRIC_PALETTE: Dict[str, str] = {
    "RTCV":             "#4DBBD5",
    "commission_rate":  "#E64B35",
    "omission_rate":    "#F39B7F",
    "prop_out_zone":    "#00A087",
}

# Probe state palette — same construction as 07_time_on_task_analysis.py, so
# the embedded mindstate panel (create_per_model_overview_figures) matches the
# standalone combined_temporal_gee_* figures it used to paste in as a PNG.
_npg_colors = list(COLORS.values())
PROBE_STATE_PALETTE: Dict[str, str] = {
    s: _npg_colors[i % len(_npg_colors)]
    for i, s in enumerate(PROBE_RESPONSE_ORDER)
}
if "about-task" in PROBE_STATE_PALETTE:
    PROBE_STATE_PALETTE["about-task"] = ABOUT_TASK_COLOR

CORRECTION_METHOD: str = _cfg.get("correction_method", "bonferroni")
OPTIMIZER: str = _cfg.get("optimizer", "powell")
RANDOM_EFFECTS: str = _cfg.get("random_effects", "~1")
GROUPS_VAR: str = _cfg.get("groups", "ID")

# Actual statsmodels formulas — driven by analysis design; placeholders:
#   {dv}   → dependent variable column (e.g. "RTCV_norm" or "commission_rate")
FORMULAS: Dict[str, Dict[str, str]] = {
    "sart_order": {
        "M0_treatment": "{dv} ~ C(treatment, Treatment('Placebo')) + task",
        "M1_additive": (
            "{dv} ~ C(treatment, Treatment('Placebo'))"
            " + C(sart_order, Treatment(1)) + task"
        ),
        "M2_interaction": (
            "{dv} ~ C(treatment, Treatment('Placebo'))"
            " * C(sart_order, Treatment(1)) + task"
        ),
    },
    "time_on_task": {
        "M0_treatment": "{dv} ~ C(treatment, Treatment('Placebo')) + task",
        "M1_additive": (
            "{dv} ~ C(treatment, Treatment('Placebo')) + time_on_task_z + task"
        ),
        "M2_interaction": (
            "{dv} ~ C(treatment, Treatment('Placebo')) * time_on_task_z + task"
        ),
    },
    "time_on_sart": {
        "M0_treatment": "{dv} ~ C(treatment, Treatment('Placebo')) + task",
        "M1_additive": (
            "{dv} ~ C(treatment, Treatment('Placebo')) + time_on_sart_z + task"
        ),
        "M2_interaction": (
            "{dv} ~ C(treatment, Treatment('Placebo')) * time_on_sart_z + task"
        ),
    },
    "sart_order_x_time_on_sart": {
        "M0_treatment": "{dv} ~ C(treatment, Treatment('Placebo')) + task",
        "M1_additive": (
            "{dv} ~ C(treatment, Treatment('Placebo'))"
            " + C(sart_order, Treatment(1)) * time_on_sart_z + task"
        ),
        "M2_interaction": (
            "{dv} ~ C(treatment, Treatment('Placebo'))"
            " * C(sart_order, Treatment(1)) * time_on_sart_z + task"
        ),
    },
}

# Human-readable formula strings for forest plot panel headers
FORMULA_DISPLAY: Dict[str, Dict[str, str]] = {
    "sart_order": {
        "M0_treatment": "{label} ~ treatment",
        "M1_additive": "{label} ~ treatment + sart_order",
        "M2_interaction": "{label} ~ treatment × sart_order",
    },
    "time_on_task": {
        "M0_treatment": "{label} ~ treatment",
        "M1_additive": "{label} ~ treatment + time_on_task",
        "M2_interaction": "{label} ~ treatment × time_on_task",
    },
    "time_on_sart": {
        "M0_treatment": "{label} ~ treatment",
        "M1_additive": "{label} ~ treatment + time_on_sart",
        "M2_interaction": "{label} ~ treatment × time_on_sart",
    },
    "sart_order_x_time_on_sart": {
        "M0_treatment": "{label} ~ treatment",
        "M1_additive": "{label} ~ treatment + block × time_on_sart",
        "M2_interaction": "{label} ~ treatment × block × time_on_sart",
    },
}


# =============================================================================
# DATA LOADING AND PREPARATION
# =============================================================================

def load_data() -> pd.DataFrame:
    """
    Load probe-level performance metrics data.

    ``omission_rate``, ``commission_rate``, and ``total_error_rate`` in
    ``DATA_PATH`` predate the confirmatory error-markers window split and do
    not match the n{N} pre-probe window pipeline (``06_error_markers_analysis.py``).
    They are overwritten here with the confirmatory-window values from
    ``ERROR_MARKERS_STATS_DIR`` (n5) so this exploratory LMM stays consistent
    with the paper's confirmatory error markers.

    Returns
    -------
    pd.DataFrame
        Probe-level data with treatment, task, sart_order, time_on_task,
        time_on_sart, and performance metric columns.
    """
    df = pd.read_csv(DATA_PATH)

    merge_keys = ["ID", "session", "task", "segment", "block", "probe_response"]
    error_cols = ["omission_rate", "commission_rate", "total_error_rate"]
    df = df.drop(columns=error_cols)

    error_path = os.path.join(ERROR_MARKERS_STATS_DIR, "error_markers.csv")
    error_df = pd.read_csv(error_path)[merge_keys + error_cols]
    error_df = error_df.drop_duplicates(subset=merge_keys)

    df = df.merge(error_df, on=merge_keys, how="left")
    print(
        f"  Merged omission/commission/total_error_rate from confirmatory "
        f"n{ERROR_MARKERS_CONFIRMATORY_WINDOW} window ({error_path})"
    )

    df["ID"] = df["ID"].astype(str)
    df["treatment"] = pd.Categorical(
        df["treatment"], categories=["Placebo", "Methylphenidate"]
    )
    print(
        f"  Loaded {len(df)} probe observations, "
        f"{df['ID'].nunique()} subjects"
    )
    return df


def prepare_data(
    df: pd.DataFrame,
    measure_cfg: Dict,
    time_cfg: Dict,
) -> pd.DataFrame:
    """
    Prepare data for a single (measure × time_predictor) LMM.

    - Drops rows with missing DV or time predictor.
    - Normalises DV globally if measure_cfg["normalize"] == "global".
    - Z-scores continuous time predictors.
    - Adds sart_order as integer factor (for C() formula handling).

    Parameters
    ----------
    df : pd.DataFrame
        Full probe-level data frame.
    measure_cfg : dict
        Measure config entry from YAML (name, label, normalize, output_subdir).
    time_cfg : dict
        Time predictor config entry from YAML (name, type, col_z, …).

    Returns
    -------
    pd.DataFrame
        Analysis-ready data frame with ``{measure}_norm`` (or raw) DV column
        and z-scored continuous predictor columns.
    """
    measure = measure_cfg["name"]
    time_name = time_cfg["name"]
    time_type = time_cfg.get("type", "continuous")
    normalize = measure_cfg.get("normalize", False)

    # For compound predictor (sart_order × time_on_sart) drop on constituent columns
    if time_type == "compound":
        drop_cols = [measure, "sart_order", "time_on_sart"]
    else:
        drop_cols = [measure, time_name]

    analysis_df = df.dropna(subset=drop_cols).copy()
    analysis_df = analysis_df[analysis_df["treatment"].notna()].copy()

    # Normalize DV
    if normalize == "global":
        vals = analysis_df[measure].values.astype(float)
        mu, sd = vals.mean(), vals.std(ddof=1)
        if sd > 0:
            analysis_df[f"{measure}_norm"] = (vals - mu) / sd
        else:
            analysis_df[f"{measure}_norm"] = 0.0
    else:
        analysis_df[f"{measure}_norm"] = analysis_df[measure]

    # Z-score continuous/compound time predictor
    col_z = time_cfg.get("col_z")
    if time_type == "compound" and col_z:
        # compound: z-score the time_on_sart component
        vals_z = analysis_df["time_on_sart"].values.astype(float)
        mu_z, sd_z = vals_z.mean(), vals_z.std(ddof=1)
        if sd_z > 0:
            analysis_df[col_z] = (vals_z - mu_z) / sd_z
        else:
            analysis_df[col_z] = 0.0
    elif time_type == "continuous" and col_z:
        vals_z = analysis_df[time_name].values.astype(float)
        mu_z, sd_z = vals_z.mean(), vals_z.std(ddof=1)
        if sd_z > 0:
            analysis_df[col_z] = (vals_z - mu_z) / sd_z
        else:
            analysis_df[col_z] = 0.0

    # Ensure sart_order is integer (C() formula needs a comparable type)
    if "sart_order" in analysis_df.columns:
        analysis_df["sart_order"] = analysis_df["sart_order"].astype(int)

    analysis_df["ID"] = analysis_df["ID"].astype(str)
    return analysis_df.reset_index(drop=True)


# =============================================================================
# MODEL FITTING
# =============================================================================

def _fit_one_lmm(
    df: pd.DataFrame,
    formula: str,
    model_name: str,
    measure: str,
) -> Tuple[pd.DataFrame, Optional[object]]:
    """
    Fit a single LMM and return a standardised coefficient table.

    Parameters
    ----------
    df : pd.DataFrame
        Analysis data.
    formula : str
        Fully resolved statsmodels formula string.
    model_name : str
        Label for this model step (e.g. "M1_additive").
    measure : str
        Original DV column name (for the ``measure`` field in output).

    Returns
    -------
    Tuple[pd.DataFrame, Optional[object]]
        ``(coef_df, fitted_result)``.  ``coef_df`` has columns:
        model, measure, coefficient, estimate, se, tvalue, pvalue, effect_type.
        ``fitted_result`` is the raw statsmodels MixedLMResults or None if
        the model cannot be identified (rank-deficient design).
    """
    model = smf.mixedlm(formula, df, groups=df[GROUPS_VAR], re_formula=RANDOM_EFFECTS)

    rank = int(np.linalg.matrix_rank(model.exog))
    ncols = int(model.exog.shape[1])
    if rank < ncols:
        print(
            f"      [{model_name}] rank-deficient design "
            f"(rank={rank} < ncols={ncols}); skipped."
        )
        return pd.DataFrame(), None

    fitted = model.fit(method=OPTIMIZER, reml=False)

    rows = []
    for name in fitted.params.index:
        rows.append({
            "model": model_name,
            "measure": measure,
            "coefficient": name,
            "estimate": fitted.params[name],
            "se": fitted.bse.get(name, np.nan),
            "tvalue": fitted.tvalues.get(name, np.nan),
            "pvalue": fitted.pvalues.get(name, np.nan),
            "effect_type": classify_effect_type_lmm(name),
        })

    return pd.DataFrame(rows), fitted


def _compute_lrt(model_null: object, model_alt: object) -> Dict:
    """
    Likelihood Ratio Test between two ML-fitted LMMs.

    Parameters
    ----------
    model_null : MixedLMResults
        Simpler model.
    model_alt : MixedLMResults
        More complex model.

    Returns
    -------
    dict
        Keys: chi2, df, pvalue, ll_null, ll_alt.
    """
    if model_null is None or model_alt is None:
        return {"chi2": np.nan, "df": np.nan, "pvalue": np.nan,
                "ll_null": np.nan, "ll_alt": np.nan}

    ll_null = model_null.llf
    ll_alt = model_alt.llf
    lr_stat = 2.0 * (ll_alt - ll_null)
    df_diff = model_alt.df_modelwc - model_null.df_modelwc

    if df_diff <= 0:
        return {"chi2": np.nan, "df": 0, "pvalue": np.nan,
                "ll_null": ll_null, "ll_alt": ll_alt}

    pvalue = 1.0 - chi2_dist.cdf(lr_stat, df_diff)
    return {"chi2": lr_stat, "df": int(df_diff), "pvalue": pvalue,
            "ll_null": ll_null, "ll_alt": ll_alt}


def run_stepped_analysis(
    df: pd.DataFrame,
    measure_cfg: Dict,
    time_cfg: Dict,
    out_dir: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Fit M0 → M1 → M2, apply correction, compute LRTs, save CSVs.

    Parameters
    ----------
    df : pd.DataFrame
        Analysis-ready data (output of prepare_data).
    measure_cfg : dict
        Measure configuration from YAML.
    time_cfg : dict
        Time predictor configuration from YAML.
    out_dir : str
        Directory for saving CSV outputs.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        (all_coefficients_df, model_comparison_df)
    """
    measure = measure_cfg["name"]
    normalize = measure_cfg.get("normalize", False)
    dv_col = f"{measure}_norm" if normalize == "global" else measure
    time_name = time_cfg["name"]
    formulas = FORMULAS[time_name]

    print(f"\n    Measure: {measure}  |  Time: {time_name}")

    fitted_models: Dict[str, object] = {}
    all_coefs: List[pd.DataFrame] = []

    for model_name, template in formulas.items():
        formula = template.format(dv=dv_col)
        print(f"      {model_name}: {formula}")
        coef_df, fitted = _fit_one_lmm(df, formula, model_name, measure)
        if not coef_df.empty:
            all_coefs.append(coef_df)
            fitted_models[model_name] = fitted

    if not all_coefs:
        return pd.DataFrame(), pd.DataFrame()

    results = pd.concat(all_coefs, ignore_index=True)

    # CIs
    results["ci_lower"] = results["estimate"] - 1.96 * results["se"]
    results["ci_upper"] = results["estimate"] + 1.96 * results["se"]

    # Bonferroni correction within each model (exclude intercepts and Group Var)
    for model_name in results["model"].unique():
        is_model = results["model"] == model_name
        testable = is_model & (results["effect_type"] != "intercept")
        pvals = results.loc[testable, "pvalue"].values
        valid = ~np.isnan(pvals)
        if valid.sum() > 1:
            _, corrected, _, _ = multipletests(
                pvals[valid], method=CORRECTION_METHOD
            )
            corrected_full = np.full(len(pvals), np.nan)
            corrected_full[valid] = corrected
            results.loc[testable, "pvalue_corrected"] = corrected_full
        elif valid.sum() == 1:
            results.loc[testable & (results["pvalue"].notna()), "pvalue_corrected"] = (
                results.loc[testable & (results["pvalue"].notna()), "pvalue"]
            )

    results["significant"] = results.get("pvalue_corrected", results["pvalue"]) < CORRECTION_ALPHA
    results["significant_corrected"] = results.get(
        "pvalue_corrected", pd.Series(np.nan, index=results.index)
    ).fillna(1.0) < CORRECTION_ALPHA

    # LRT comparisons
    lrt_rows = []
    for null_name, alt_name, label in [
        ("M0_treatment", "M1_additive", "M1_vs_M0"),
        ("M1_additive", "M2_interaction", "M2_vs_M1"),
    ]:
        if null_name in fitted_models and alt_name in fitted_models:
            lrt = _compute_lrt(fitted_models[null_name], fitted_models[alt_name])
            lrt_rows.append({
                "comparison": label,
                "null_model": null_name,
                "alt_model": alt_name,
                "measure": measure,
                "time_predictor": time_name,
                **lrt,
                "significant": lrt["pvalue"] < CORRECTION_ALPHA
                if not np.isnan(lrt["pvalue"]) else False,
            })

    lrt_df = pd.DataFrame(lrt_rows)

    # Save CSVs and model summaries
    os.makedirs(out_dir, exist_ok=True)
    results.to_csv(os.path.join(out_dir, "all_coefficients.csv"), index=False)
    lrt_df.to_csv(os.path.join(out_dir, "model_comparison.csv"), index=False)

    with open(os.path.join(out_dir, "model_summaries.txt"), "w") as fh:
        for name, fitted in fitted_models.items():
            fh.write(f"\n{'='*60}\n{name}\n{'='*60}\n")
            fh.write(str(fitted.summary()))
            fh.write(f"\nLog-Likelihood: {fitted.llf:.4f}\n")

    return results, lrt_df


# =============================================================================
# VISUALIZATION
# =============================================================================

def _build_formula_display(
    time_cfg: Dict, label: str
) -> Dict[str, str]:
    """Build human-readable formula strings for forest plot panel titles."""
    return {
        k: v.format(label=label)
        for k, v in FORMULA_DISPLAY[time_cfg["name"]].items()
    }


def create_forest_plot(
    results: pd.DataFrame,
    lrt_df: pd.DataFrame,
    measure_cfg: Dict,
    time_cfg: Dict,
) -> None:
    """
    Generate a stepped forest plot for one (measure × time_predictor) pair.

    Parameters
    ----------
    results : pd.DataFrame
        Stacked coefficient table (M0 + M1 + M2).
    lrt_df : pd.DataFrame
        LRT comparison table.
    measure_cfg : dict
        Measure configuration.
    time_cfg : dict
        Time predictor configuration.
    """
    if results.empty:
        return

    label = measure_cfg["label"]
    time_name = time_cfg["name"]
    formula_strings = _build_formula_display(time_cfg, label)

    title = f"{ANALYSIS_NAME}: {label} × {time_cfg['label']}"

    fig = create_stepped_forest_plot(
        results=results,
        title=title,
        lrt_results=lrt_df,
        formula_strings=formula_strings,
    )
    if fig is None:
        return

    _fig_subdir = os.path.join(PERFORMANCE_FIGURES_DIR, measure_cfg["output_subdir"], time_name)
    os.makedirs(_fig_subdir, exist_ok=True)
    out_stem = os.path.join(_fig_subdir, f"forest_{measure_cfg['output_subdir']}_{time_name}_stepped")
    save_figure(fig, out_stem)
    plt.close(fig)
    print(f"    Forest plot saved: forest_{measure_cfg['output_subdir']}_{time_name}_stepped")


def create_treatment_raincloud(
    df: pd.DataFrame,
    measure_cfg: Dict,
) -> None:
    """
    Raincloud plot of the measure by treatment condition.

    Aggregated to subject-level means before plotting.

    Parameters
    ----------
    df : pd.DataFrame
        Full probe-level data for this measure (all time predictors share it).
    measure_cfg : dict
        Measure configuration.
    """
    measure = measure_cfg["name"]
    label = measure_cfg["label"]

    plot_df = (
        df.dropna(subset=[measure])
        .groupby(["ID", "treatment"], observed=True)[measure]
        .mean()
        .reset_index()
    )
    if plot_df.empty:
        return

    _metric_dir = os.path.join(PERFORMANCE_FIGURES_DIR, measure_cfg["output_subdir"])
    os.makedirs(_metric_dir, exist_ok=True)
    out_stem = os.path.join(_metric_dir, f"raincloud_{measure_cfg['output_subdir']}_treatment")

    fig, _ = create_raincloud_plot(
        data=plot_df,
        x="treatment",
        y=measure,
        hue=None,
        title=f"{label} — Treatment Effect",
        ylabel=label,
        save_path=out_stem,
    )
    plt.close(fig)
    print(f"    Raincloud saved: raincloud_{measure_cfg['output_subdir']}_treatment")


# =============================================================================
# COMBINED TEMPORAL PLOT
# =============================================================================

def _load_coefs_for_metric(
    measure_subdir: str,
    time_name: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load pre-computed coefficient and LRT tables for one (metric × time) pair.

    Parameters
    ----------
    measure_subdir : str
        Output subdirectory for the metric (e.g. "rtcv", "commission_rate").
    time_name : str
        Time predictor name ("time_on_task" or "time_on_sart").

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        (coef_df, lrt_df) — empty DataFrames if files are missing.
    """
    subdir = os.path.join(STATS_DIR, measure_subdir, time_name)
    coef_path = os.path.join(subdir, "all_coefficients.csv")
    lrt_path = os.path.join(subdir, "model_comparison.csv")
    coef_df = pd.read_csv(coef_path) if os.path.exists(coef_path) else pd.DataFrame()
    lrt_df = pd.read_csv(lrt_path) if os.path.exists(lrt_path) else pd.DataFrame()
    return coef_df, lrt_df


def create_combined_temporal_lmm_plot(
    df: pd.DataFrame,
    measure_cfg: Dict,
    mode: str,
) -> Optional[plt.Figure]:
    """
    Combined figure for ONE metric: line facet + additive + interaction forest panels.

    Mirrors ``create_combined_time_on_task_plot`` from ``07_time_on_task_analysis.py``
    (which shows one panel per mental state). Here there is ONE line facet for the
    metric plus two forest columns (M1 additive β, M2 interaction β).

    Layout (GridSpec 1 × 3, width_ratios=[3, 1.1, 1.1]):
    - Col 0 : line facet — metric mean over time bins, MPH vs Placebo.
    - Col 1 : additive time effect β (M1_additive).
    - Col 2 : MPH × time interaction β (M2_interaction), shared y with Col 1.

    Parameters
    ----------
    df : pd.DataFrame
        Full probe-level performance data (output of ``load_data``).
    measure_cfg : dict
        Single measure entry from ``MEASURES`` (name, label, output_subdir, …).
    mode : str
        Time predictor. Must be ``"time_on_task"`` or ``"time_on_sart"``.

    Returns
    -------
    Optional[plt.Figure]
        Matplotlib figure, or ``None`` if no coefficient files are found.
    """
    if mode not in ("time_on_task", "time_on_sart"):
        raise ValueError(
            f"mode must be 'time_on_task' or 'time_on_sart', got '{mode}'. "
            "For compound 'sart_order_x_time_on_sart' use "
            "create_combined_block_x_time_plot()."
        )

    measure    = measure_cfg["name"]
    label      = measure_cfg["label"]
    color      = METRIC_PALETTE.get(measure, "#888888")
    subdir     = measure_cfg["output_subdir"]
    mode_label = mode.replace("_", " ")

    n_bins     = 8   if mode == "time_on_task" else 4
    washout_x  = 4.0 if mode == "time_on_task" else None
    time_z_col = f"{mode}_z"

    additive_coef    = time_z_col
    interaction_coef = (
        f"C(treatment, Treatment('Placebo'))[T.Methylphenidate]:{time_z_col}"
    )

    # ------------------------------------------------------------------
    # Load pre-computed coefficients
    # ------------------------------------------------------------------
    coef_df, lrt_df = _load_coefs_for_metric(subdir, mode)
    if coef_df.empty:
        print(f"    No coefficient file for {measure} × {mode}; skipping.")
        return None

    # ------------------------------------------------------------------
    # Bin raw time predictor for line facet
    # ------------------------------------------------------------------
    work_df = df[df[mode].notna() & df[measure].notna()].copy()
    bin_labels_all = [f"Q{i + 1}" for i in range(n_bins)]
    work_df["time_bin"] = pd.qcut(
        work_df[mode],
        q=n_bins,
        labels=bin_labels_all,
        duplicates="drop",
    )

    subj_agg = (
        work_df.groupby(["ID", "treatment", "time_bin"], observed=True)[measure]
        .mean()
        .reset_index()
    )
    summary = (
        subj_agg.groupby(["treatment", "time_bin"], observed=True)[measure]
        .agg(["mean", "sem"])
        .reset_index()
    )
    present_bins = sorted(
        summary["time_bin"].unique(),
        key=lambda x: int(str(x)[1:]),
    )

    # ------------------------------------------------------------------
    # Figure skeleton
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(16, 5))
    gs = gridspec.GridSpec(
        1, 3,
        width_ratios=[3, 1.1, 1.1],
        figure=fig,
        wspace=0.5,
    )

    # ------------------------------------------------------------------
    # Panel 0: line facet
    # ------------------------------------------------------------------
    ax_line = fig.add_subplot(gs[0, 0])

    for treat in ["Placebo", "Methylphenidate"]:
        tdata = summary[summary["treatment"] == treat].sort_values("time_bin")
        if tdata.empty:
            continue
        y  = tdata["mean"].values
        se = tdata["sem"].values
        ls = "-"  if treat == "Methylphenidate" else "--"
        al = 1.0  if treat == "Methylphenidate" else 0.65
        lbl = treat if treat == "Methylphenidate" else "Placebo"
        if mode == "time_on_task" and len(y) == 8:
            # Q1-Q4 at 0-3, Q5-Q8 at 5-8 — visual break at the rest period
            x = np.array([0, 1, 2, 3, 5, 6, 7, 8])
            ax_line.plot(x[:4], y[:4], color=color, alpha=al, linestyle=ls,
                         lw=2, marker="o", ms=5, label=lbl)
            ax_line.plot(x[4:], y[4:], color=color, alpha=al, linestyle=ls,
                         lw=2, marker="o", ms=5)
            ax_line.fill_between(x[:4], y[:4] - se[:4], y[:4] + se[:4],
                                 color=color, alpha=al * 0.2)
            ax_line.fill_between(x[4:], y[4:] - se[4:], y[4:] + se[4:],
                                 color=color, alpha=al * 0.2)
        else:
            x = np.arange(len(tdata))
            ax_line.plot(x, y, color=color, alpha=al, linestyle=ls, lw=2,
                         marker="o", ms=5, label=lbl)
            ax_line.fill_between(x, y - se, y + se, color=color, alpha=al * 0.2)

    ax_line.set_title(label, fontweight="bold", fontsize=12, color=color)
    ax_line.set_ylabel("Mean", fontsize=10)
    ax_line.set_xlabel(mode_label.title(), fontsize=10)
    if mode == "time_on_task" and len(present_bins) == 8:
        ax_line.set_xticks([0, 1, 2, 3, 5, 6, 7, 8])
        ax_line.set_xticklabels(['Q1','Q2','Q3','Q4','Q5','Q6','Q7','Q8'],
                                fontsize=9, rotation=45)
        ax_line.set_xlim(-0.5, 8.5)
    else:
        ax_line.set_xticks(np.arange(len(present_bins)))
        ax_line.set_xticklabels(present_bins, fontsize=9, rotation=45)
    ax_line.spines[["top", "right"]].set_visible(False)

    if mode == "time_on_task":
        trans_br = blended_transform_factory(ax_line.transData, ax_line.transAxes)
        ax_line.add_line(Line2D([0,   3.3], [-0.14, -0.14], transform=trans_br,
                                color="#888888", lw=0.9, clip_on=False))
        ax_line.add_line(Line2D([4.7, 8.0], [-0.14, -0.14], transform=trans_br,
                                color="#888888", lw=0.9, clip_on=False))
        ax_line.text(1.5,       -0.17, "SART 1", transform=trans_br,
                     ha="center", va="top", fontsize=9, color="#555555",
                     fontweight="bold", clip_on=False)
        ax_line.text(washout_x, -0.17, "rest",   transform=trans_br,
                     ha="center", va="top", fontsize=9, color="#666666",
                     style="italic", clip_on=False)
        ax_line.text(6.5,       -0.17, "SART 2", transform=trans_br,
                     ha="center", va="top", fontsize=9, color="#555555",
                     fontweight="bold", clip_on=False)
        ax_line.add_line(Line2D([washout_x, washout_x], [0.97, -0.17],
                                transform=trans_br, color="#888888",
                                linestyle=":", linewidth=1.2, alpha=0.75,
                                clip_on=False, zorder=2))

    ax_line.legend(loc="upper right", fontsize=9, frameon=False)

    # ------------------------------------------------------------------
    # Helper: extract a single coefficient row from coef_df
    # ------------------------------------------------------------------
    def _get_coef(model_name: str, coef_name: str) -> Optional[Dict]:
        mask = (
            (coef_df["model"] == model_name)
            & (coef_df["coefficient"] == coef_name)
        )
        if not mask.any():
            return None
        r = coef_df[mask].iloc[0]
        p = (
            float(r["pvalue_corrected"])
            if "pvalue_corrected" in r.index and pd.notna(r["pvalue_corrected"])
            else float(r["pvalue"])
        )
        return {
            "beta": float(r["estimate"]),
            "low":  float(r["ci_lower"]),
            "high": float(r["ci_upper"]),
            "p":    p,
        }

    m1_data = _get_coef("M1_additive",    additive_coef)
    m2_data = _get_coef("M2_interaction", interaction_coef)

    lrt_m2_p: Optional[float] = None
    if not lrt_df.empty:
        row_lrt = lrt_df[lrt_df["comparison"] == "M2_vs_M1"]
        if not row_lrt.empty:
            lrt_m2_p = float(row_lrt.iloc[0]["pvalue"])

    # ------------------------------------------------------------------
    # Panels 1 & 2: single-row forest plots
    # ------------------------------------------------------------------
    ax_add = fig.add_subplot(gs[0, 1])
    ax_int = fig.add_subplot(gs[0, 2], sharey=ax_add)

    def _draw_single_row(
        ax: plt.Axes,
        data: Optional[Dict],
        title: str,
        xlabel: str,
        subtitle: str = "",
    ) -> None:
        ax.axvline(0, color="gray", linestyle="--", alpha=0.5, lw=1)
        if data is not None:
            is_sig = data["p"] < CORRECTION_ALPHA
            ls     = "-"  if is_sig else "--"
            al     = 1.0  if is_sig else 0.4
            ax.plot(
                [data["low"], data["high"]], [0, 0],
                color=color, linestyle=ls, lw=2.5, alpha=al,
                solid_capstyle="round",
            )
            ax.scatter(
                data["beta"], 0,
                color=color, s=100, marker="o", zorder=10,
                alpha=al, edgecolors="black", linewidths=0.8,
            )
            star = (
                "***" if data["p"] < 0.001
                else "**" if data["p"] < 0.01
                else "*"  if data["p"] < 0.05
                else "ns"
            )
            trans = blended_transform_factory(ax.transAxes, ax.transData)
            ax.text(
                1.05, 0, star,
                transform=trans, va="center", ha="left",
                fontsize=18 if is_sig else 13,
                fontweight="bold" if is_sig else "normal",
                color=color, alpha=al, clip_on=False,
            )
            beta_txt = f"β = {data['beta']:.3f}"
            ax.text(
                0.5, -0.28, beta_txt,
                transform=ax.transAxes,
                ha="center", va="top", fontsize=9,
                color=color, clip_on=False,
            )
        ax.set_ylim(-1, 1)
        ax.set_yticks([0])
        ax.set_yticklabels([label], fontweight="bold", fontsize=9)
        ax.set_xlabel(xlabel, fontweight="bold", fontsize=9)
        ax.set_title(title, fontweight="bold", fontsize=11)
        if subtitle:
            ax.text(0.5, 1.04, subtitle, transform=ax.transAxes,
                    ha="center", va="bottom", fontsize=8,
                    color="#E64B35" if subtitle.startswith("LRT") and lrt_m2_p is not None and lrt_m2_p < 0.05 else "#666666",
                    fontstyle="italic")
        ax.spines[["top", "right"]].set_visible(False)

    lrt_subtitle = ""
    if lrt_m2_p is not None:
        lrt_subtitle = f"LRT M2 vs M1: p = {lrt_m2_p:.3f}"

    _draw_single_row(
        ax_add,
        m1_data,
        title="Time Effect\n(M1 additive)",
        xlabel=f"β — {mode_label} effect",
    )
    _draw_single_row(
        ax_int,
        m2_data,
        title="MPH × Time\n(M2 interaction)",
        xlabel=f"β — MPH × {mode_label}",
        subtitle=lrt_subtitle,
    )
    ax_int.tick_params(axis="y", which="both", length=0)
    plt.setp(ax_int.get_yticklabels(), visible=False)

    fig.suptitle(
        f"{ANALYSIS_NAME}\n{label} — {mode_label}",
        fontsize=12, fontweight="bold", y=1.02,
    )
    plt.tight_layout(rect=[0, 0.08, 1, 0.97])
    return fig


def create_combined_block_x_time_plot(
    df: pd.DataFrame,
    measure_cfg: Dict,
) -> Optional[plt.Figure]:
    """
    Combined figure for the compound ``sart_order × time_on_sart`` predictor.

    The line facet shows four lines: Placebo × SART1, Placebo × SART2,
    MPH × SART1, MPH × SART2 — with treatment encoded as solid/dashed and
    SART block as full/half opacity.  The two forest columns show:
    - Col 1: ``time_on_sart_z`` β from M1_additive (within-block temporal slope)
    - Col 2: ``C(sart_order, Treatment(1))[T.2]:time_on_sart_z`` β from M2_interaction
             (does the temporal slope differ between SART1 and SART2?)

    Parameters
    ----------
    df : pd.DataFrame
        Full probe-level performance data.
    measure_cfg : dict
        Single measure entry from ``MEASURES``.

    Returns
    -------
    Optional[plt.Figure]
        Matplotlib figure, or ``None`` if no coefficient file is found.
    """
    PREDICTOR = "sart_order_x_time_on_sart"
    N_BINS    = 4

    measure = measure_cfg["name"]
    label   = measure_cfg["label"]
    color   = METRIC_PALETTE.get(measure, "#888888")
    subdir  = measure_cfg["output_subdir"]

    coef_df, lrt_df = _load_coefs_for_metric(subdir, PREDICTOR)
    if coef_df.empty:
        print(f"    No coefficient file for {measure} × {PREDICTOR}; skipping.")
        return None

    # ------------------------------------------------------------------
    # Bin time_on_sart per sart_order context
    # ------------------------------------------------------------------
    work_df = df[
        df[measure].notna() & df["time_on_sart"].notna() & df["sart_order"].notna()
    ].copy()
    work_df["sart_order"] = work_df["sart_order"].astype(int)

    bin_labels = [f"Q{i + 1}" for i in range(N_BINS)]
    # Bin globally so Q1-Q4 are comparable across SART blocks
    work_df["time_bin"] = pd.qcut(
        work_df["time_on_sart"],
        q=N_BINS,
        labels=bin_labels,
        duplicates="drop",
    )

    subj_agg = (
        work_df.groupby(["ID", "treatment", "sart_order", "time_bin"], observed=True)[measure]
        .mean()
        .reset_index()
    )
    summary = (
        subj_agg.groupby(["treatment", "sart_order", "time_bin"], observed=True)[measure]
        .agg(["mean", "sem"])
        .reset_index()
    )

    present_bins = sorted(summary["time_bin"].unique(), key=lambda x: int(str(x)[1:]))

    # ------------------------------------------------------------------
    # Coefficient definitions for multi-row forests
    # ------------------------------------------------------------------
    from utils import LABEL_EFFECT_TYPE_COLORS

    _TC = LABEL_EFFECT_TYPE_COLORS["treatment"]
    _MC = LABEL_EFFECT_TYPE_COLORS["moderator"]
    _IC = LABEL_EFFECT_TYPE_COLORS["interaction"]

    # M1 forest: 4 rows, all non-intercept/task/random terms
    M1_COEF_ORDER = [
        "C(treatment, Treatment('Placebo'))[T.Methylphenidate]",
        "C(sart_order, Treatment(1))[T.2]",
        "time_on_sart_z",
        "C(sart_order, Treatment(1))[T.2]:time_on_sart_z",
    ]
    M1_COEF_META = {
        "C(treatment, Treatment('Placebo'))[T.Methylphenidate]":            ("MPH",             _TC),
        "C(sart_order, Treatment(1))[T.2]":                                  ("SART2 vs SART1",  _MC),
        "time_on_sart_z":                                                     ("Time-on-SART",    _MC),
        "C(sart_order, Treatment(1))[T.2]:time_on_sart_z":                  ("SART2 × Time",    _IC),
    }

    # M2 forest: ALL 7 non-intercept/task/random M2 terms.
    # First 4 are the same as M1 (re-estimated); last 3 are the new MPH× terms.
    # A visual separator will be drawn between row index 3 and 4.
    M2_COEF_ORDER = [
        "C(treatment, Treatment('Placebo'))[T.Methylphenidate]",
        "C(sart_order, Treatment(1))[T.2]",
        "time_on_sart_z",
        "C(sart_order, Treatment(1))[T.2]:time_on_sart_z",
        "C(treatment, Treatment('Placebo'))[T.Methylphenidate]:C(sart_order, Treatment(1))[T.2]",
        "C(treatment, Treatment('Placebo'))[T.Methylphenidate]:time_on_sart_z",
        "C(treatment, Treatment('Placebo'))[T.Methylphenidate]:C(sart_order, Treatment(1))[T.2]:time_on_sart_z",
    ]
    M2_COEF_META = {
        "C(treatment, Treatment('Placebo'))[T.Methylphenidate]":                                                               ("MPH",             _TC),
        "C(sart_order, Treatment(1))[T.2]":                                                                                     ("SART2 vs SART1",  _MC),
        "time_on_sart_z":                                                                                                        ("Time-on-SART",    _MC),
        "C(sart_order, Treatment(1))[T.2]:time_on_sart_z":                                                                     ("SART2 × Time",    _IC),
        "C(treatment, Treatment('Placebo'))[T.Methylphenidate]:C(sart_order, Treatment(1))[T.2]":                              ("MPH × SART2",     _IC),
        "C(treatment, Treatment('Placebo'))[T.Methylphenidate]:time_on_sart_z":                                                ("MPH × Time",      _IC),
        "C(treatment, Treatment('Placebo'))[T.Methylphenidate]:C(sart_order, Treatment(1))[T.2]:time_on_sart_z":              ("MPH × SART2 × Time", _IC),
    }

    def _row(model_name: str, coef_name: str) -> Optional[Dict]:
        mask = (coef_df["model"] == model_name) & (coef_df["coefficient"] == coef_name)
        if not mask.any():
            return None
        r = coef_df[mask].iloc[0]
        p = (
            float(r["pvalue_corrected"])
            if "pvalue_corrected" in r.index and pd.notna(r["pvalue_corrected"])
            else float(r["pvalue"])
        )
        return {"beta": float(r["estimate"]), "low": float(r["ci_lower"]),
                "high": float(r["ci_upper"]), "p": p}

    m1_rows = [_row("M1_additive",    c) for c in M1_COEF_ORDER]
    m2_rows = [_row("M2_interaction", c) for c in M2_COEF_ORDER]

    lrt_m2_p: Optional[float] = None
    if not lrt_df.empty:
        row_lrt = lrt_df[lrt_df["comparison"] == "M2_vs_M1"]
        if not row_lrt.empty:
            lrt_m2_p = float(row_lrt.iloc[0]["pvalue"])

    n_m1 = len(M1_COEF_ORDER)
    n_m2 = len(M2_COEF_ORDER)

    # ------------------------------------------------------------------
    # Shared forest-row drawing helper (stars inside panel, no overflow)
    # ------------------------------------------------------------------
    def _draw_forest_rows(ax: plt.Axes, coef_order: list, meta: dict,
                          rows: list, ylim_top: int) -> None:
        """Draw CI bars + dots + in-panel significance labels.

        Project rule: significant rows get a colored ● prefix before their
        y-tick label; non-significant rows get a grey ● so the bullet column
        stays visually aligned.
        """
        ax.axvline(0, color="gray", linestyle="--", alpha=0.5, lw=1)
        y_pos = list(range(ylim_top - 1, -1, -1))

        sig_flags = []
        for yi, (coef, data) in enumerate(zip(coef_order, rows)):
            y   = y_pos[yi]
            lbl_str, c = meta[coef]
            is_sig = data is not None and data["p"] < CORRECTION_ALPHA
            sig_flags.append(is_sig)
            if data is None:
                continue
            ls  = "-"  if is_sig else "--"
            al  = 1.0  if is_sig else 0.4
            ax.plot([data["low"], data["high"]], [y, y],
                    color=c, linestyle=ls, lw=2.5, alpha=al, solid_capstyle="round")
            ax.scatter(data["beta"], y, color=c, s=80, marker="o",
                       zorder=10, alpha=al, edgecolors="black", linewidths=0.8)
            star = ("***" if data["p"] < 0.001 else "**" if data["p"] < 0.01
                    else "*" if data["p"] < 0.05 else "ns")
            trans = blended_transform_factory(ax.transAxes, ax.transData)
            ax.text(1.03, y, star, transform=trans, va="center", ha="left",
                    fontsize=14 if is_sig else 10,
                    fontweight="bold" if is_sig else "normal",
                    color=c, alpha=al, clip_on=False)

        ax.set_ylim(-0.8, ylim_top - 0.2)
        ax.set_yticks(y_pos)
        ax.set_xlabel("β (95% CI)", fontweight="bold", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)

        # ── Significance dot before label (project rule) ──────────────────
        # Single right-aligned string "● label" / "  label" so the dot
        # always appears as the FIRST character reading left → right,
        # regardless of label length.
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)
        trans_l = blended_transform_factory(ax.transAxes, ax.transData)
        for yi, (coef, is_sig) in enumerate(zip(coef_order, sig_flags)):
            y          = y_pos[yi]
            lbl_str, c = meta[coef]
            # Significant: colored "● label"; non-significant: grey "  label"
            full_lbl = ("● " + lbl_str) if is_sig else ("  " + lbl_str)
            ax.text(-0.015, y, full_lbl, transform=trans_l,
                    va="center", ha="right", fontsize=9,
                    fontweight="bold" if is_sig else "normal",
                    color=c if is_sig else "#aaaaaa",
                    clip_on=False)

    # ------------------------------------------------------------------
    # Figure skeleton
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(18, max(5, 1.2 * n_m2)))
    gs = gridspec.GridSpec(1, 3, width_ratios=[2.8, 1.2, 1.5], figure=fig, wspace=0.65)

    # ------------------------------------------------------------------
    # Panel 0: 4-line facet (treatment × sart_order)
    # ------------------------------------------------------------------
    ax_line = fig.add_subplot(gs[0, 0])

    BLOCK_ALPHA = {1: 1.0, 2: 0.55}
    BLOCK_LABEL = {1: "SART 1", 2: "SART 2"}

    for sart in [1, 2]:
        for treat in ["Placebo", "Methylphenidate"]:
            tdata = (
                summary[(summary["treatment"] == treat) & (summary["sart_order"] == sart)]
                .sort_values("time_bin")
            )
            if tdata.empty:
                continue
            x   = np.arange(len(tdata))
            y   = tdata["mean"].values
            se  = tdata["sem"].values
            ls  = "-"  if treat == "Methylphenidate" else "--"
            al  = BLOCK_ALPHA[sart]
            lbl = f"MPH {BLOCK_LABEL[sart]}" if treat == "Methylphenidate" else f"PCB {BLOCK_LABEL[sart]}"
            ax_line.plot(x, y, color=color, alpha=al, linestyle=ls, lw=2,
                         marker="o", ms=5, label=lbl)
            ax_line.fill_between(x, y - se, y + se, color=color, alpha=al * 0.15)

    ax_line.set_title(label, fontweight="bold", fontsize=12, color=color)
    ax_line.set_ylabel("Mean", fontsize=10)
    ax_line.set_xlabel("Time-on-SART (Q1–Q4)", fontsize=10)
    ax_line.set_xticks(np.arange(len(present_bins)))
    ax_line.set_xticklabels(present_bins, fontsize=9, rotation=45)
    ax_line.spines[["top", "right"]].set_visible(False)
    ax_line.legend(loc="upper right", fontsize=8, frameon=False, ncol=2)

    # ------------------------------------------------------------------
    # Panel 1: M1 additive — 4-row forest
    # ------------------------------------------------------------------
    ax_add = fig.add_subplot(gs[0, 1])
    _draw_forest_rows(ax_add, M1_COEF_ORDER, M1_COEF_META, m1_rows, n_m1)
    ax_add.set_title("M1 Additive\nBlock × Time", fontweight="bold", fontsize=11)

    # ------------------------------------------------------------------
    # Panel 2: M2 full model — 7-row forest with separator after row 4
    # ------------------------------------------------------------------
    lrt_subtitle = f"LRT M2 vs M1: p = {lrt_m2_p:.3f}" if lrt_m2_p is not None else ""
    lrt_clr = "#E64B35" if (lrt_m2_p is not None and lrt_m2_p < 0.05) else "#666666"

    ax_int = fig.add_subplot(gs[0, 2])
    _draw_forest_rows(ax_int, M2_COEF_ORDER, M2_COEF_META, m2_rows, n_m2)
    ax_int.set_title("M2 Interaction\nMPH × Block × Time", fontweight="bold", fontsize=11)

    # Dashed separator between re-estimated M1 terms and new M2 interaction terms
    # M2 has 7 rows displayed top→bottom: y positions [6,5,4,3,2,1,0]
    # The separator falls between y=3 (SART2×Time) and y=2 (MPH×SART2)
    ax_int.axhline(2.5, color="#aaaaaa", linestyle=":", lw=1.2, alpha=0.8)

    if lrt_subtitle:
        ax_int.text(0.5, 1.04, lrt_subtitle, transform=ax_int.transAxes,
                    ha="center", va="bottom", fontsize=8,
                    color=lrt_clr, fontstyle="italic")

    fig.suptitle(
        f"{ANALYSIS_NAME}\n{label} — Block × SART Time",
        fontsize=12, fontweight="bold", y=1.02,
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.97])
    return fig


# =============================================================================
# PER-MODEL OVERVIEW FIGURES
# =============================================================================

def create_per_model_overview_figures(
    df: pd.DataFrame,
    measures: List[Dict],
) -> None:
    """
    Generate one publication-ready overview figure per model type.

    Layout per figure (22 × 16 in):
    - Top row  (height ratio 3): imshow of the mindstate combined temporal GEE.
    - Bottom section (height ratio 2.5): compact 5-column custom performance panel.
      For each metric column:
        • Row 0 (tall)  — line plot: binned temporal trend, MPH vs Placebo.
        • Row 1 (short) — mini forest: 1–2 key coefficient dots with CI bars.

    Parameters
    ----------
    df : pd.DataFrame
        Full probe-level performance data (output of ``load_data``).
    measures : list of dict
        Measure configs from ``MEASURES``.
    """
    from utils import LABEL_EFFECT_TYPE_COLORS

    COMBINED_DIR = os.path.join(FIGURES_DIR, "combined")
    os.makedirs(COMBINED_DIR, exist_ok=True)

    _TC = LABEL_EFFECT_TYPE_COLORS["treatment"]
    _MC = LABEL_EFFECT_TYPE_COLORS["moderator"]
    _IC = LABEL_EFFECT_TYPE_COLORS["interaction"]

    # ── model-type configurations ──────────────────────────────────────────
    # forest_rows: (coefficient_name, short_label, color, model_name, source_subdir)
    # source_subdir selects which stats/<measure>/<source_subdir>/ coefficient
    # file the row reads from — always == model_key, EXCEPT sart_order_x_
    # time_on_sart's first two rows, which read the PREREGISTERED categorical
    # sart_order model (H1a: mental_state/marker ~ treatment * sart_order) so
    # the reported additive/interaction SART-order effects match the
    # confirmatory analysis exactly. Rows 3-4 are H1a's exploratory extension
    # — additive, then MPH-interaction, continuous probe position — from the
    # compound model.
    _MPH = "C(treatment, Treatment('Placebo'))[T.Methylphenidate]"
    MODEL_CONFIGS = [
        {
            "key":   "time_on_task",
            "label": "Time-on-Task",
            "time_col":   "time_on_task",
            "n_bins": 8,
            "compound": False,
            "forest_rows": [
                (_MPH,                      "MPH",      _TC, "M2_interaction", "time_on_task"),
                ("time_on_task_z",         "Time",     _MC, "M2_interaction", "time_on_task"),
                (f"{_MPH}:time_on_task_z", "MPH×Time", _IC, "M2_interaction", "time_on_task"),
            ],
        },
        {
            "key":   "time_on_sart",
            "label": "Time-on-SART",
            "time_col":   "time_on_sart",
            "n_bins": 4,
            "compound": False,
            "forest_rows": [
                (_MPH,                      "MPH",      _TC, "M2_interaction", "time_on_sart"),
                ("time_on_sart_z",         "Time",     _MC, "M2_interaction", "time_on_sart"),
                (f"{_MPH}:time_on_sart_z", "MPH×Time", _IC, "M2_interaction", "time_on_sart"),
            ],
        },
        {
            "key":   "sart_order_x_time_on_sart",
            "label": "Block × SART Time",
            "time_col":   "time_on_sart",
            "n_bins": 4,
            "compound": True,
            # Rows 1-2 = PREREGISTERED H1a (marker ~ treatment * sart_order):
            # additive block effect, then the treatment × block interaction
            # that IS H1a. Rows 3-4 = H1a's exploratory probe-position
            # extension (additive, then MPH interaction).
            "forest_rows": [
                ("C(sart_order, Treatment(1))[T.2]",
                 "SART\nOrder", _MC, "M1_additive", "sart_order"),
                (f"{_MPH}:C(sart_order, Treatment(1))[T.2]",
                 "MPH×SART\nOrder (H1a)", _IC, "M2_interaction", "sart_order"),
                ("time_on_sart_z",
                 "Probe", _MC, "M1_additive", "sart_order_x_time_on_sart"),
                (f"{_MPH}:time_on_sart_z",
                 "MPH×Probe", _IC, "M2_interaction", "sart_order_x_time_on_sart"),
            ],
        },
    ]

    for model_cfg in MODEL_CONFIGS:
        model_key  = model_cfg["key"]
        model_lbl  = model_cfg["label"]
        time_col   = model_cfg["time_col"]
        n_bins     = model_cfg["n_bins"]
        is_cmpd    = model_cfg["compound"]
        forest_def = model_cfg["forest_rows"]
        n_frows    = len(forest_def)

        fig = plt.figure(figsize=(20, 11))
        fig.patch.set_facecolor("white")

        # outer: mindstate row + performance section — margins pulled in tight
        # so no dead space is left between suptitle / panels / figure edges
        # (bbox_inches="tight" on save only trims the outer perimeter, not
        # gaps sandwiched between real artists, so the margins must be set
        # explicitly here rather than relying on tight_layout).
        outer = gridspec.GridSpec(
            2, 1,
            height_ratios=[3, 2.3],
            hspace=0.07,
            left=0.022, right=0.995, top=0.945, bottom=0.045,
            figure=fig,
        )

        # ── Mindstate panel (top) — already internally lettered (A)-(H/I) ──
        # Drawn natively (not pasted from a pre-rendered PNG via imshow) so the
        # composite figure — and its SVG export — stays fully vector/editable.
        mindstate_coef_path = os.path.join(STATS_DIR, model_key, "all_coefficients.csv")
        mindstate_lrt_path  = os.path.join(STATS_DIR, model_key, "model_comparison.csv")
        if os.path.exists(mindstate_coef_path):
            ms_coefs = normalize_gee_results(pd.read_csv(mindstate_coef_path))
            ms_lrt = (
                normalize_gee_model_comparison(pd.read_csv(mindstate_lrt_path))
                if os.path.exists(mindstate_lrt_path) else None
            )
            if model_key == "sart_order_x_time_on_sart":
                # G/H forests read the PREREGISTERED categorical sart_order
                # model (H1a), not the compound one — see
                # create_combined_block_x_time_gee_plot docstring.
                so_coef_path = os.path.join(STATS_DIR, "sart_order", "all_coefficients.csv")
                ms_so_coefs = normalize_gee_results(pd.read_csv(so_coef_path))
                create_combined_block_x_time_gee_plot(
                    df=df,
                    gee_df=ms_coefs,
                    lrt_df=ms_lrt,
                    probe_state_palette=PROBE_STATE_PALETTE,
                    sart_order_gee_df=ms_so_coefs,
                    state_order=KEY_MENTAL_STATES,
                    fig=fig,
                    subplot_spec=outer[0],
                )
            else:
                create_combined_time_on_task_plot(
                    df=df,
                    gee_df=ms_coefs,
                    lrt_df=ms_lrt,
                    probe_state_palette=PROBE_STATE_PALETTE,
                    state_order=KEY_MENTAL_STATES,
                    mode=model_key,
                    fig=fig,
                    subplot_spec=outer[0],
                )
        else:
            ax_ms = fig.add_subplot(outer[0])
            ax_ms.text(0.5, 0.5, f"(mindstate/{model_key} — not yet generated)",
                       ha="center", va="center", transform=ax_ms.transAxes,
                       fontsize=10, color="#aaaaaa", style="italic")
            ax_ms.set_xticks([]); ax_ms.set_yticks([])
            for sp in ax_ms.spines.values():
                sp.set_visible(False)

        # ── Performance section (bottom) ─────────────────────────────────
        n_metrics = len(measures)
        forest_h  = 0.55 + 0.20 * n_frows   # kept small — temporal panel gets the space
        inner = gridspec.GridSpecFromSubplotSpec(
            2, n_metrics,
            subplot_spec=outer[1],
            height_ratios=[2.7, forest_h],
            hspace=0.16,
            wspace=0.28,
        )

        for ci, meas_cfg in enumerate(measures):
            measure = meas_cfg["name"]
            label   = meas_cfg["label"]
            subdir  = meas_cfg["output_subdir"]
            color   = METRIC_PALETTE.get(measure, "#888888")

            if measure not in df.columns:
                continue

            # load coefficients — one file per distinct source_subdir referenced
            # by this model's forest rows (usually just model_key; the block×
            # time model's first two rows instead read the preregistered
            # sart_order model — see MODEL_CONFIGS comment above)
            coef_dfs = {}
            for src in {row[4] for row in forest_def}:
                _coef_path = os.path.join(STATS_DIR, subdir, src, "all_coefficients.csv")
                coef_dfs[src] = pd.read_csv(_coef_path) if os.path.exists(_coef_path) else pd.DataFrame()

            # ── Line plot (top cell) ──────────────────────────────────────
            ax_ln = fig.add_subplot(inner[0, ci])
            work  = df[df[time_col].notna() & df[measure].notna()].copy()
            bins  = [f"Q{i+1}" for i in range(n_bins)]
            work["_bin"] = pd.qcut(
                work[time_col], q=n_bins, labels=bins, duplicates="drop",
            )

            if is_cmpd:
                work["sart_order"] = work["sart_order"].astype(int)
                subj = (
                    work.groupby(["ID", "treatment", "sart_order", "_bin"], observed=True)[measure]
                    .mean().reset_index()
                )
                summ = (
                    subj.groupby(["treatment", "sart_order", "_bin"], observed=True)[measure]
                    .agg(["mean", "sem"]).reset_index()
                )
                summ["_qn"] = summ["_bin"].map(lambda b: int(str(b)[1:])).astype(int)
                present = sorted(summ["_bin"].unique(), key=lambda b: int(str(b)[1:]))
                # Block on the x-axis: SART1 quartiles at x=0-3, SART2 at x=5-8,
                # 2 lines (MPH solid / Placebo dashed) in the metric colour —
                # mirrors the split-axis presentation of the time_on_task model.
                _xpos = {1: np.array([0, 1, 2, 3]), 2: np.array([5, 6, 7, 8])}
                for treat in ["Placebo", "Methylphenidate"]:
                    ls = "-"  if treat == "Methylphenidate" else "--"
                    al = 1.0  if treat == "Methylphenidate" else 0.60
                    for blk in [1, 2]:
                        seg = summ[
                            (summ["treatment"] == treat) & (summ["sart_order"] == blk)
                        ].sort_values("_qn")
                        if seg.empty:
                            continue
                        x  = _xpos[blk][seg["_qn"].to_numpy() - 1]
                        y  = seg["mean"].values
                        se = seg["sem"].values
                        ax_ln.plot(x, y, color=color, alpha=al, ls=ls, lw=1.6,
                                   marker="o", ms=3.5)
                        ax_ln.fill_between(x, y - se, y + se, color=color, alpha=al * 0.15)
                ax_ln.set_xlabel("SART quartile", fontsize=7, labelpad=1)
            else:
                subj = (
                    work.groupby(["ID", "treatment", "_bin"], observed=True)[measure]
                    .mean().reset_index()
                )
                summ = (
                    subj.groupby(["treatment", "_bin"], observed=True)[measure]
                    .agg(["mean", "sem"]).reset_index()
                )
                present = sorted(summ["_bin"].unique(), key=lambda b: int(str(b)[1:]))
                for treat in ["Placebo", "Methylphenidate"]:
                    seg = summ[summ["treatment"] == treat].sort_values("_bin")
                    if seg.empty:
                        continue
                    y  = seg["mean"].values
                    se = seg["sem"].values
                    ls = "-"  if treat == "Methylphenidate" else "--"
                    al = 1.0  if treat == "Methylphenidate" else 0.60
                    if model_key == "time_on_task" and len(y) == 8:
                        # Q1-Q4 at 0-3, Q5-Q8 at 5-8 — visual break at rest
                        x = np.array([0, 1, 2, 3, 5, 6, 7, 8])
                        ax_ln.plot(x[:4], y[:4], color=color, alpha=al, ls=ls,
                                   lw=1.6, marker="o", ms=3.5)
                        ax_ln.plot(x[4:], y[4:], color=color, alpha=al, ls=ls,
                                   lw=1.6, marker="o", ms=3.5)
                        ax_ln.fill_between(x[:4], y[:4] - se[:4], y[:4] + se[:4],
                                           color=color, alpha=al * 0.15)
                        ax_ln.fill_between(x[4:], y[4:] - se[4:], y[4:] + se[4:],
                                           color=color, alpha=al * 0.15)
                    else:
                        x = np.arange(len(seg))
                        ax_ln.plot(x, y, color=color, alpha=al, ls=ls, lw=1.6,
                                   marker="o", ms=3.5)
                        ax_ln.fill_between(x, y - se, y + se, color=color, alpha=al * 0.15)
                ax_ln.set_xlabel("Time quartile", fontsize=7, labelpad=1)

            panel_letter = chr(65 + ci)  # (A), (B), (C), (D), (E) — new outer panels
            ax_ln.text(-0.06, 1.14, f"({panel_letter})", transform=ax_ln.transAxes,
                       fontsize=11, fontweight="bold", va="top", ha="left", color="#333333")
            ax_ln.set_title(label, fontsize=11, fontweight="bold", color=color, pad=3)
            if is_cmpd or (model_key == "time_on_task" and len(present) == 8):
                ax_ln.set_xticks([0, 1, 2, 3, 5, 6, 7, 8])
                ax_ln.set_xticklabels(
                    (['Q1','Q2','Q3','Q4','Q1','Q2','Q3','Q4'] if is_cmpd
                     else ['Q1','Q2','Q3','Q4','Q5','Q6','Q7','Q8']),
                    fontsize=7.5,
                )
                ax_ln.set_xlim(-0.5, 8.5)
                # Dotted vertical line at rest gap centre
                ax_ln.axvline(4.0, color='#888888', ls=':', lw=0.8, alpha=0.55, zorder=2)
                # SART 1 / rest / SART 2 labels inside panel at top
                _trans_ln = blended_transform_factory(ax_ln.transData, ax_ln.transAxes)
                ax_ln.text(1.5, 0.96, "SART 1", transform=_trans_ln,
                           ha='center', va='top', fontsize=7, color='#555555',
                           fontweight='bold', clip_on=True)
                ax_ln.text(4.0, 0.96, "rest",   transform=_trans_ln,
                           ha='center', va='top', fontsize=7, color='#666666',
                           style='italic', clip_on=True)
                ax_ln.text(6.5, 0.96, "SART 2", transform=_trans_ln,
                           ha='center', va='top', fontsize=7, color='#555555',
                           fontweight='bold', clip_on=True)
            else:
                ax_ln.set_xticks(np.arange(len(present)))
                ax_ln.set_xticklabels([str(b) for b in present], fontsize=8.5)
            ax_ln.tick_params(axis="both", labelsize=9, length=2, pad=1)
            ax_ln.spines[["top", "right"]].set_visible(False)
            if ci == 0:
                ax_ln.set_ylabel("Mean", fontsize=9.5, fontweight="bold", labelpad=2)
            else:
                ax_ln.set_ylabel("")

            # ── Mini forest (bottom cell) ─────────────────────────────────
            ax_fr = fig.add_subplot(inner[1, ci])
            ax_fr.axvline(0, color="#bbbbbb", ls="--", lw=0.7, alpha=0.7)

            y_pos = list(range(n_frows - 1, -1, -1))
            for yi, (coef_name, coef_lbl, coef_c, model_name, src) in enumerate(forest_def):
                yv = y_pos[yi]
                coef_df_m = coef_dfs[src]
                if coef_df_m.empty:
                    ax_fr.scatter([0], [yv], color="#dddddd", s=30,
                                  marker="o", zorder=3)
                    continue
                mask = (
                    (coef_df_m["model"] == model_name)
                    & (coef_df_m["coefficient"] == coef_name)
                )
                if not mask.any():
                    ax_fr.scatter([0], [yv], color="#dddddd", s=25,
                                  marker="D", zorder=3)
                    continue
                row    = coef_df_m[mask].iloc[0]
                beta   = float(row["estimate"])
                lo     = float(row["ci_lower"])
                hi     = float(row["ci_upper"])
                # prefer corrected p; fall back to raw
                p_corr = row.get("pvalue_corrected")
                p_val  = (
                    float(p_corr) if pd.notna(p_corr)
                    else float(row["pvalue"])
                )
                is_sig = p_val < CORRECTION_ALPHA
                al_ci  = 1.0 if is_sig else 0.22
                al_dot = 1.0 if is_sig else 0.28

                ax_fr.plot([lo, hi], [yv, yv], color=coef_c, lw=2.5, alpha=al_ci,
                           solid_capstyle="round")
                ax_fr.scatter([beta], [yv], color=coef_c, s=70, zorder=5,
                              alpha=al_dot,
                              edgecolors="white" if is_sig else "none",
                              linewidths=0.8)
                if is_sig:
                    star = ("***" if p_val < 0.001 else "**" if p_val < 0.01 else "*")
                    ax_fr.text(hi, yv, f" {star}", va="center", ha="left",
                               fontsize=11, color=coef_c, fontweight="bold",
                               clip_on=False)

            # y-tick labels: colored by effect type, bold if significant
            tick_labels, tick_colors = [], []
            for fd in forest_def:
                tick_labels.append(fd[1])
                tick_colors.append(fd[2])

            ax_fr.set_yticks(y_pos)
            ax_fr.set_yticklabels(tick_labels, fontsize=9.5, fontweight="bold")
            for lbl, col in zip(ax_fr.get_yticklabels(), tick_colors):
                lbl.set_color(col)
            ax_fr.set_ylim(-0.7, n_frows - 0.3)
            ax_fr.tick_params(axis="both", labelsize=8.5, length=2, pad=1)
            ax_fr.spines[["top", "right"]].set_visible(False)
            if ci == 0:
                ax_fr.set_xlabel("β (std.)", fontsize=9.5, fontweight="bold", labelpad=2)
            else:
                ax_fr.set_xlabel("")

        fig.suptitle(
            f"Time-on-Task  ·  {model_lbl}  ·  Overview",
            fontsize=17, fontweight="bold", y=0.995,
        )

        out = os.path.join(COMBINED_DIR, f"per_model_{model_key}")
        save_figure(fig, out)
        plt.close(fig)
        print(f"  ✓ Per-model overview: {model_key}")


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    """Run the full performance LMM pipeline for all measure × time_predictor pairs."""
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(PERFORMANCE_FIGURES_DIR, exist_ok=True)
    os.makedirs(STATS_DIR, exist_ok=True)

    print(f"\n{'='*70}")
    print(f"  {ANALYSIS_NAME}")
    print(f"{'='*70}\n")

    print("Loading data...")
    df_raw = load_data()

    for measure_cfg in MEASURES:
        measure = measure_cfg["name"]
        if measure not in df_raw.columns:
            print(f"\n  SKIP: column '{measure}' not found in data")
            continue

        print(f"\n{'─'*60}")
        print(f"  Measure: {measure_cfg['label']}  [{measure}]")
        print(f"{'─'*60}")

        # Treatment raincloud is computed once per measure (across all time analyses)
        create_treatment_raincloud(df_raw, measure_cfg)

        for time_cfg in TIME_PREDICTORS:
            time_name = time_cfg["name"]
            time_type = time_cfg.get("type", "continuous")

            # Compound predictors use constituent columns, not the predictor name itself
            if time_type == "compound":
                missing = [c for c in ("sart_order", "time_on_sart") if c not in df_raw.columns]
                if missing:
                    print(f"  SKIP: missing columns {missing} for compound predictor '{time_name}'")
                    continue
            elif time_name not in df_raw.columns:
                print(f"  SKIP: column '{time_name}' not found in data")
                continue

            # Output dir: stats/{measure_subdir}/{time_predictor_name}/
            out_dir = os.path.join(
                STATS_DIR, measure_cfg["output_subdir"], time_name
            )
            os.makedirs(out_dir, exist_ok=True)

            analysis_df = prepare_data(df_raw, measure_cfg, time_cfg)
            n_obs = len(analysis_df)
            n_subj = analysis_df["ID"].nunique()
            print(f"\n    Time predictor: {time_cfg['label']}  [{time_name}]")
            print(f"    N = {n_obs} observations, {n_subj} subjects")

            if n_obs < 30:
                print(f"    SKIP: too few observations ({n_obs} < 30)")
                continue

            results, lrt_df = run_stepped_analysis(
                analysis_df, measure_cfg, time_cfg, out_dir
            )

            if results.empty:
                print(f"    No results produced for {measure} × {time_name}")
                continue

            create_forest_plot(results, lrt_df, measure_cfg, time_cfg)

            # Print significant effects (corrected p < alpha) for the winning model
            if not results.empty:
                sig = results[
                    results.get("pvalue_corrected", results["pvalue"])
                    .fillna(1.0)
                    .lt(CORRECTION_ALPHA)
                    & (results["effect_type"] != "intercept")
                ]
                if not sig.empty:
                    print(f"    Significant effects (corrected p < {CORRECTION_ALPHA}):")
                    for _, row in sig.iterrows():
                        print(
                            f"      [{row['model']}] {row['coefficient']}: "
                            f"β={row['estimate']:.4f}, "
                            f"p_corr={row.get('pvalue_corrected', row['pvalue']):.4f}"
                        )

    # ------------------------------------------------------------------
    # Combined temporal plots — one per metric × continuous time predictor
    # ------------------------------------------------------------------
    print("\nGenerating combined temporal LMM plots (one per metric)...")
    for mode in ("time_on_task", "time_on_sart"):
        for measure_cfg in MEASURES:
            measure = measure_cfg["name"]
            if measure not in df_raw.columns:
                continue
            fig_combined = create_combined_temporal_lmm_plot(df_raw, measure_cfg, mode)
            if fig_combined is not None:
                _fig_dir = os.path.join(PERFORMANCE_FIGURES_DIR, measure_cfg["output_subdir"], mode)
                os.makedirs(_fig_dir, exist_ok=True)
                out_stem = os.path.join(
                    _fig_dir,
                    f"combined_temporal_lmm_{measure_cfg['output_subdir']}_{mode}",
                )
                save_figure(fig_combined, out_stem)
                plt.close(fig_combined)
                print(f"  Saved: combined_temporal_lmm_{measure_cfg['output_subdir']}_{mode}")

    print("\nGenerating combined block × time LMM plots (one per metric)...")
    for measure_cfg in MEASURES:
        measure = measure_cfg["name"]
        if measure not in df_raw.columns:
            continue
        fig_bxt = create_combined_block_x_time_plot(df_raw, measure_cfg)
        if fig_bxt is not None:
            _fig_dir = os.path.join(
                PERFORMANCE_FIGURES_DIR, measure_cfg["output_subdir"], "sart_order_x_time_on_sart"
            )
            os.makedirs(_fig_dir, exist_ok=True)
            out_stem = os.path.join(
                _fig_dir,
                f"combined_block_x_time_lmm_{measure_cfg['output_subdir']}",
            )
            save_figure(fig_bxt, out_stem)
            plt.close(fig_bxt)
            print(f"  Saved: combined_block_x_time_lmm_{measure_cfg['output_subdir']}")

    # ------------------------------------------------------------------
    # Per-model overview figures (mindstate + condensed performance)
    # ------------------------------------------------------------------
    print("\nGenerating per-model overview figures...")
    create_per_model_overview_figures(df_raw, MEASURES)

    print(f"\n{'='*70}")
    print(f"  {ANALYSIS_NAME.upper()} COMPLETE")
    print(f"  Outputs: {os.path.join('Analysis/05_behavioral/outputs/07_time_on_task')}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
