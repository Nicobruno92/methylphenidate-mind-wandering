#!/usr/bin/env python3
"""
01 — Peripheral Physiology LMM Analysis
=======================================

Pre-registered statistical analysis of peripheral physiological markers
(ECG, EDA, RSP) using Linear Mixed Models, mirroring the pupil and EEG
markers pipelines so that all modalities share identical statistics,
forest plots and combined plots.

Hypothesis (pre-registration §Hypothesis 3)
-------------------------------------------
Methylphenidate induces changes in behavioural and physiological markers
associated with task-unrelated thoughts. Each marker is tested with an
interaction model:

    marker ~ treatment × mental_state + task + (1 | participant)

Stepped LMM (M0 → M1 → M2) with LRT comparisons:
  M0_treatment : marker_norm ~ treatment + task
  M0_mindstate : marker_norm ~ mental_state + task        (exploratory baseline)
  M1_additive  : marker_norm ~ treatment + mental_state + task
  M2_interaction : marker_norm ~ treatment * mental_state + task

Reference categories: Placebo (treatment), on-task (mental_state).

Confirmatory markers (pre-registered)
-------------------------------------
  ECG  : hr_mean, hrv_rmssd
  EDA  : scl_mean (tonic), scr_mean (phasic)
  RESP : rsp_rate_mean, rrv_RRV_RMSSD

Exploratory markers (post-hoc)
------------------------------
Frequency-domain HRV, additional EDA / RSP variability measures, etc.

Outputs
-------
Analysis/07_peripheral/stats/outputs/01_peripheral_lmm/
    figures/   — forest plots, raincloud plots, combined plots (PNG + SVG)
    stats/     — confirmatory_stepped_results.csv,
                 confirmatory_model_comparison_lrt.csv
Analysis/07_peripheral/stats/outputs/02_exploratory/
    figures/   — exploratory equivalents
    stats/     — exploratory_stepped_results.csv, exploratory LRT

Usage
-----
    conda activate peripherals
    python Analysis/07_peripheral/stats/01_peripheral_lmm.py
"""

import os
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import pandas as pd
import yaml

# === PROJECT ROOT ============================================================
# stats/ -> peripheral/ -> Analysis/ -> repo root
_STATS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT: str = str(_STATS_DIR.parents[2])

# Shared stats + plotting utilities from the behavioural pipeline.
sys.path.insert(0, os.path.join(PROJECT_ROOT, "Analysis", "05_behavioral"))

from utils import (  # noqa: E402
    run_stepped_lmm,
    create_stepped_forest_plot,
    create_raincloud_plot,
    save_figure,
    TREATMENT_PALETTE,
    CORRECTION_ALPHA,
    create_combined_horizontal_lmm_plot,
    remove_probe_outliers,
    remove_participant_outliers,
)

# === CONFIGURATION ===========================================================
_CFG_PATH = _STATS_DIR / "config.yaml"
with open(_CFG_PATH) as _f:
    _CFG = yaml.safe_load(_f)

PROCESSED_DIR: str = os.path.join(PROJECT_ROOT, _CFG["project"]["processed_dir"])
INPUT_DATA:   str = os.path.join(PROCESSED_DIR, "unified_probe_data.csv")

OUTPUT_DIR:  str = os.path.join(PROJECT_ROOT, _CFG["output"]["peripheral_lmm"]["dir"])
FIGURES_DIR: str = os.path.join(PROJECT_ROOT, _CFG["output"]["peripheral_lmm"]["figures"])
STATS_DIR:   str = os.path.join(PROJECT_ROOT, _CFG["output"]["peripheral_lmm"]["stats"])

EXPLORATORY_DIR:       str = os.path.join(PROJECT_ROOT, _CFG["output"]["peripheral_exploratory"]["dir"])
EXPLORATORY_FIG_DIR:   str = os.path.join(PROJECT_ROOT, _CFG["output"]["peripheral_exploratory"]["figures"])
EXPLORATORY_STATS_DIR: str = os.path.join(PROJECT_ROOT, _CFG["output"]["peripheral_exploratory"]["stats"])

KEY_MENTAL_STATES:    List[str] = _CFG["key_mental_states"]
PROBE_RESPONSE_ORDER: List[str] = _CFG["probe_response_order"]

# LMM config — inject key_mental_states so the fitter is decoupled from
# behavioural.utils.config (each pipeline owns its list).
LMM_CONFIG: Dict = {
    **_CFG["statistics"]["peripheral_lmm"],
    "key_mental_states": KEY_MENTAL_STATES,
}

CONFIRMATORY_MARKERS: List[Dict] = _CFG["markers"]["confirmatory"]
EXPLORATORY_MARKERS:  List[Dict] = _CFG["markers"]["exploratory"]

# Canonical formulas for the stepped forest plot panel titles — derived from
# the same YAML the fitter consumes so panel titles can never drift from the
# formulas actually fitted.
FORMULA_STRINGS: Dict[str, str] = {
    item["name"]: item["formula"].replace("{measure}", "marker").replace("*", "×")
    for item in LMM_CONFIG["stepped_formulas"]
}

# === OUTLIER REMOVAL =========================================================
_OUTLIER_CFG = _CFG.get("outliers", {})
PROBE_OUTLIER_METHOD: str      = _OUTLIER_CFG.get("method", "zscore")
PROBE_OUTLIER_THRESHOLD: float = float(_OUTLIER_CFG.get("threshold", 3.0))
PROBE_OUTLIER_SCOPE: str       = _OUTLIER_CFG.get("scope", "global")
PARTICIPANT_EXCLUSION_SD: float = float(_OUTLIER_CFG.get("participant_exclusion_sd", 3.0))
MIN_PROBES_AFTER_REMOVAL: int   = int(_OUTLIER_CFG.get("min_probes_after_removal", 5))


# === DATA LOADING ============================================================

def load_data(input_path: str = INPUT_DATA) -> pd.DataFrame:
    """Load the unified peripheral probe dataset prepared by Stage 00.

    Returns a probe-level DataFrame with all peripheral markers and the
    standard column contract (ID / session / task / probe_response /
    treatment).
    """
    assert os.path.exists(input_path), (
        f"Unified dataset not found: {input_path}\n"
        "Run 00_prepare_peripheral_dataset.py first."
    )
    df = pd.read_csv(input_path)

    # Enforce Placebo as the treatment reference (project-wide convention).
    df["treatment"] = pd.Categorical(
        df["treatment"], categories=["Placebo", "Methylphenidate"],
    )

    # Enforce on-task as the mental-state reference.
    other_states = [s for s in KEY_MENTAL_STATES if s != "on-task"]
    df["probe_response"] = pd.Categorical(
        df["probe_response"], categories=["on-task"] + other_states,
    )

    print(
        f"   Loaded {len(df)} probes, {df['ID'].nunique()} subjects, "
        f"{df['session'].nunique()} sessions"
    )
    return df


# === STATISTICAL ANALYSIS ====================================================

def run_lmm_for_markers(
    df: pd.DataFrame,
    markers: List[Dict],
    stats_out_dir: str,
    label: str,
) -> pd.DataFrame:
    """Fit stepped LMMs (M0 → M1 → M2) for a list of peripheral markers."""
    all_results = []
    all_comparisons = []

    for marker in markers:
        measure = marker["name"]
        if measure not in df.columns:
            print(f"   [SKIP] {measure} — column not in dataset")
            continue

        n_valid = df[measure].notna().sum()
        if n_valid < 20:
            print(f"   [SKIP] {measure} — only {n_valid} non-null rows")
            continue

        df_m, n_probes = remove_probe_outliers(
            df, measure, PROBE_OUTLIER_METHOD, PROBE_OUTLIER_THRESHOLD, PROBE_OUTLIER_SCOPE
        )
        df_m, excl = remove_participant_outliers(
            df_m, measure, PARTICIPANT_EXCLUSION_SD, MIN_PROBES_AFTER_REMOVAL
        )
        print(
            f"   Fitting {measure} ({label}) — "
            f"{n_probes} probe outliers removed, {len(excl)} participants excluded..."
        )
        lmm_cfg = {**LMM_CONFIG, "normalize": marker["normalize"]} if "normalize" in marker else LMM_CONFIG
        results, comparison = run_stepped_lmm(df_m, measure, lmm_cfg)

        if len(results) > 0:
            results["marker_label"]  = marker["label"]
            results["analysis_type"] = label
            all_results.append(results)

        if len(comparison) > 0:
            comparison["measure"]       = measure
            comparison["marker_label"]  = marker["label"]
            comparison["analysis_type"] = label
            all_comparisons.append(comparison)

    if not all_results:
        return pd.DataFrame()

    combined = pd.concat(all_results, ignore_index=True)
    combined.to_csv(os.path.join(stats_out_dir, f"{label}_stepped_results.csv"),
                    index=False)
    if all_comparisons:
        pd.concat(all_comparisons, ignore_index=True).to_csv(
            os.path.join(stats_out_dir, f"{label}_model_comparison_lrt.csv"),
            index=False,
        )
    return combined


# === VISUALIZATION — FOREST PLOTS ============================================

def create_forest_plots(
    results: pd.DataFrame,
    stats_out_dir: str,
    fig_out_dir: str,
    analysis_name: str,
) -> None:
    """Stepped forest plots (M0 / M0_ms / M1 / M2) — one per marker."""
    if results.empty:
        return

    lrt_path = os.path.join(stats_out_dir, f"{analysis_name}_model_comparison_lrt.csv")
    lrt_df = pd.read_csv(lrt_path) if os.path.exists(lrt_path) else pd.DataFrame()

    for measure in results["measure"].unique():
        m_results = results[results["measure"] == measure].copy()
        m_lrt = (
            lrt_df[lrt_df["measure"] == measure].copy()
            if not lrt_df.empty and "measure" in lrt_df.columns
            else pd.DataFrame()
        )
        label = m_results["marker_label"].iloc[0]
        fig = create_stepped_forest_plot(
            m_results,
            title=f"Peripheral {analysis_name.capitalize()}: {label}",
            lrt_results=m_lrt,
            formula_strings=FORMULA_STRINGS,
        )
        if fig:
            save_figure(fig, os.path.join(fig_out_dir, f"forest_{measure}"))
            plt.close(fig)
            print(f"   ✓ Forest plot: {label}")


# === VISUALIZATION — RAINCLOUD PLOTS =========================================

def create_raincloud_plots(
    df: pd.DataFrame,
    measure: str,
    label: str,
    fig_out_dir: str,
) -> None:
    """Three rainclouds per marker: treatment, mental_state, interaction."""
    sub = df[df["probe_response"].isin(KEY_MENTAL_STATES) & df[measure].notna()].copy()
    if sub.empty:
        return

    # 1) Treatment effect
    t_data = sub.groupby(["ID", "treatment"])[measure].mean().reset_index()
    if len(t_data) > 0:
        fig, _ = create_raincloud_plot(
            data=t_data, x="treatment", y=measure, hue=None,
            title=f"{label} — Treatment Effect",
            ylabel=label, xlabel="Treatment",
            save_path=os.path.join(fig_out_dir, f"{measure}_treatment"),
        )
        plt.close(fig)

    # 2) Mental state effect
    m_data = sub.groupby(["ID", "probe_response"])[measure].mean().reset_index()
    m_data["probe_response"] = pd.Categorical(
        m_data["probe_response"], categories=PROBE_RESPONSE_ORDER, ordered=True,
    )
    m_data = m_data.sort_values("probe_response")
    if len(m_data) > 0:
        fig, _ = create_raincloud_plot(
            data=m_data, x="probe_response", y=measure, hue=None,
            title=f"{label} — Mental State Effect",
            ylabel=label, xlabel="Mental State",
            save_path=os.path.join(fig_out_dir, f"{measure}_mental_state"),
        )
        plt.close(fig)

    # 3) Treatment × Mental state interaction
    i_data = (
        sub.groupby(["ID", "treatment", "probe_response"])[measure]
           .mean().reset_index()
    )
    i_data["probe_response"] = pd.Categorical(
        i_data["probe_response"], categories=PROBE_RESPONSE_ORDER, ordered=True,
    )
    i_data = i_data.sort_values("probe_response")
    if len(i_data) > 0:
        fig, _ = create_raincloud_plot(
            data=i_data, x="probe_response", y=measure, hue="treatment",
            title=f"{label} — Treatment × Mental State",
            ylabel=label, xlabel="Mental State",
            palette=TREATMENT_PALETTE,
            save_path=os.path.join(fig_out_dir, f"{measure}_interaction"),
        )
        plt.close(fig)


# === REPORTING ===============================================================

def print_significant_effects(results: pd.DataFrame, label: str) -> None:
    """Print significant effects (FDR-corrected) for quick inspection."""
    if results.empty:
        return
    pval_col = "pvalue_corrected" if "pvalue_corrected" in results.columns else "pvalue"
    not_intercept = results["effect_type"] != "intercept"
    sig = results[not_intercept & (results[pval_col].fillna(1.0) < CORRECTION_ALPHA)]
    if sig.empty:
        print(f"\n   No significant effects ({label}).")
        return
    print(f"\n   Significant effects ({label}, corrected p < {CORRECTION_ALPHA}):")
    for _, row in sig.iterrows():
        print(
            f"     {row['measure']} [{row['model']}] "
            f"{row['coefficient']}: β={row['estimate']:.3f}, "
            f"p={row[pval_col]:.4f}"
        )


# === MAIN ====================================================================

def _winner_from_lrt(lrt_path: str, measure: str) -> str:
    """Resolve the LMM combined-plot winning model from the LRT table."""
    if not os.path.exists(lrt_path):
        return "M1_additive"
    lrt = pd.read_csv(lrt_path)
    if "comparison" not in lrt.columns:
        return "M1_additive"
    m2 = lrt[(lrt["measure"] == measure) & (lrt["comparison"] == "M2_vs_M1")]
    if not m2.empty and bool(m2.iloc[0].get("significant", False)):
        return "M2_interaction"
    return "M1_additive"


def main() -> None:
    print("=" * 80)
    print("01 — PERIPHERAL LMM ANALYSIS")
    print("=" * 80)

    for d in [OUTPUT_DIR, FIGURES_DIR, STATS_DIR,
              EXPLORATORY_DIR, EXPLORATORY_FIG_DIR, EXPLORATORY_STATS_DIR]:
        os.makedirs(d, exist_ok=True)

    print("\nLoading unified peripheral dataset...")
    df = load_data()

    # ── CONFIRMATORY ──────────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("CONFIRMATORY ANALYSIS (pre-registered)")
    print("─" * 60)

    conf_results = run_lmm_for_markers(
        df, CONFIRMATORY_MARKERS, STATS_DIR, label="confirmatory",
    )

    if not conf_results.empty:
        print("\nGenerating confirmatory forest plots...")
        create_forest_plots(conf_results, STATS_DIR, FIGURES_DIR, "confirmatory")

        print("\nGenerating confirmatory raincloud plots...")
        for marker in CONFIRMATORY_MARKERS:
            measure = marker["name"]
            if measure in df.columns and df[measure].notna().sum() >= 20:
                create_raincloud_plots(df, measure, marker["label"], FIGURES_DIR)
                print(f"   ✓ Raincloud: {marker['label']}")

        print_significant_effects(conf_results, "confirmatory")

        print("\nGenerating combined horizontal LMM plots (confirmatory)...")
        lrt_path = os.path.join(STATS_DIR, "confirmatory_model_comparison_lrt.csv")
        for marker in CONFIRMATORY_MARKERS:
            measure = marker["name"]
            if measure not in df.columns or conf_results.empty:
                continue
            wm = _winner_from_lrt(lrt_path, measure)
            fig = create_combined_horizontal_lmm_plot(
                data=df, lmm_results=conf_results, measure=measure,
                measure_label=marker["label"],
                model="M1_additive", winning_model=wm,
                state_order=KEY_MENTAL_STATES, reference_state="on-task",
                save_path=os.path.join(FIGURES_DIR, f"combined_horizontal_{measure}"),
            )
            plt.close(fig)
            print(f"   ✓ Combined horizontal: {marker['label']} (winner: {wm})")

    # ── EXPLORATORY ───────────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("EXPLORATORY ANALYSIS (post-hoc — hypothesis-generating)")
    print("─" * 60)

    expl_results = run_lmm_for_markers(
        df, EXPLORATORY_MARKERS, EXPLORATORY_STATS_DIR, label="exploratory",
    )

    if not expl_results.empty:
        print("\nGenerating exploratory forest plots...")
        create_forest_plots(expl_results, EXPLORATORY_STATS_DIR,
                            EXPLORATORY_FIG_DIR, "exploratory")

        print("\nGenerating exploratory raincloud plots...")
        for marker in EXPLORATORY_MARKERS:
            measure = marker["name"]
            if measure in df.columns and df[measure].notna().sum() >= 20:
                create_raincloud_plots(df, measure, marker["label"],
                                       EXPLORATORY_FIG_DIR)
                print(f"   ✓ Raincloud: {marker['label']}")

        print_significant_effects(expl_results, "exploratory")

        print("\nGenerating combined horizontal LMM plots (exploratory)...")
        lrt_path = os.path.join(EXPLORATORY_STATS_DIR,
                                "exploratory_model_comparison_lrt.csv")
        for marker in EXPLORATORY_MARKERS:
            measure = marker["name"]
            if measure not in df.columns or expl_results.empty:
                continue
            wm = _winner_from_lrt(lrt_path, measure)
            fig = create_combined_horizontal_lmm_plot(
                data=df, lmm_results=expl_results, measure=measure,
                measure_label=marker["label"],
                model="M1_additive", winning_model=wm,
                state_order=KEY_MENTAL_STATES, reference_state="on-task",
                save_path=os.path.join(EXPLORATORY_FIG_DIR,
                                       f"combined_horizontal_{measure}"),
            )
            plt.close(fig)
            print(f"   ✓ Combined horizontal: {marker['label']} (winner: {wm})")

    print("\n" + "=" * 80)
    print("✓ PERIPHERAL LMM ANALYSIS COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
