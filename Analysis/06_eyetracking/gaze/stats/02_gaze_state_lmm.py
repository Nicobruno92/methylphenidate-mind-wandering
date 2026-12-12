#!/usr/bin/env python3
"""
02 - Gaze State-Epoch LMM Analysis
====================================

Statistical analysis of gaze markers derived from the pre-probe **state
window** (12 s before each thought probe) using Linear Mixed Models.

Data source
-----------
``data/processed/gaze/unified_state_probe_data.csv`` (desc-state_features.tsv)

Features are computed directly over the concatenated pre-probe sample window
without per-trial aggregation.  A 10 s fixation spanning the window is counted
as one fixation of 10 000 ms — faithfully representing the sustained gaze
state before each probe.  This is the **scientifically preferred** source for
sustained-attention analyses because it avoids averaging artefacts introduced
by the short (∼2 s) SART trial segmentation.

Hypothesis (pre-registration, H3 — state-epoch adaptation)
-----------------------------------------------------------
Methylphenidate induces changes in sustained gaze state associated with
task-unrelated thoughts, as captured by gaze features in the 12 s window
preceding each thought probe:

    marker ~ treatment * mental_state + task + (1 | participant)

Stepped model comparison (M0 → M1 → M2) with LRT.

Reference categories: Placebo (treatment), on-task (mental_state).

Confirmatory markers (pre-registered; state-epoch adaptation)
-------------------------------------------------------------
  - fixation_n              : Number of fixations in the pre-probe window
  - fixation_duration_mean  : Mean fixation duration (ms)
  - fixation_location_rate  : Proportion of fixations inside Kanizsa ROI

Exploratory markers
-------------------
  - fixation_outside_aoi_n  : Fixations outside the Kanizsa AOI (spatial exploration)
  - off_screen_sample_pct   : Sample-level off-screen gaze (%)
  - saccade_*               : Saccade count, amplitude, velocity, angle
  - fixation_duration_*     : Duration variability and total dwell time
  - gaze_path_length_px     : Scanpath length
  - gaze_{x,y}_{mean,std}   : Gaze position / dispersion

Note: fixation_off_screen_n/pct are currently available only for subjects
whose Stage 2 was re-run after that feature was added; they are automatically
skipped when n_valid < 20.

Outputs
-------
Analysis/06_eyetracking/gaze/stats/outputs/03_gaze_state_lmm/
  figures/   — confirmatory forest plots + raincloud plots (PNG + SVG)
  stats/     — confirmatory_stepped_results.csv,
               confirmatory_model_comparison_lrt.csv

Analysis/06_eyetracking/gaze/stats/outputs/04_state_exploratory/
  figures/   — exploratory forest + raincloud plots (flagged)
  stats/     — exploratory_stepped_results.csv,
               exploratory_model_comparison_lrt.csv

Usage
-----
    conda activate eyetracking
    python Analysis/06_eyetracking/gaze/stats/02_gaze_state_lmm.py
"""

import os
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import pandas as pd
import yaml

# === PROJECT ROOT ============================================================

_STATS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT: str = str(_STATS_DIR.parents[3])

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

# Input — state epoch source
PROCESSED_DIR: str = os.path.join(PROJECT_ROOT, _CFG["project"]["processed_dir"])
INPUT_DATA: str = os.path.join(PROCESSED_DIR, "unified_state_probe_data.csv")

# Output directories
CONF_DIR: str = os.path.join(PROJECT_ROOT, _CFG["output"]["gaze_state_lmm"]["dir"])
CONF_FIG_DIR: str = os.path.join(PROJECT_ROOT, _CFG["output"]["gaze_state_lmm"]["figures"])
CONF_STATS_DIR: str = os.path.join(PROJECT_ROOT, _CFG["output"]["gaze_state_lmm"]["stats"])

EXPL_DIR: str = os.path.join(PROJECT_ROOT, _CFG["output"]["gaze_state_exploratory"]["dir"])
EXPL_FIG_DIR: str = os.path.join(PROJECT_ROOT, _CFG["output"]["gaze_state_exploratory"]["figures"])
EXPL_STATS_DIR: str = os.path.join(PROJECT_ROOT, _CFG["output"]["gaze_state_exploratory"]["stats"])

# Mental states
KEY_MENTAL_STATES: List[str] = _CFG["key_mental_states"]
PROBE_RESPONSE_ORDER: List[str] = _CFG["probe_response_order"]

# LMM config — same formulas / optimiser as the evoked pipeline
LMM_CONFIG: Dict = {**_CFG["statistics"]["gaze_lmm"], "key_mental_states": KEY_MENTAL_STATES}

CONFIRMATORY_MARKERS: List[Dict] = _CFG["markers"]["confirmatory"]
EXPLORATORY_MARKERS: List[Dict] = _CFG["markers"]["exploratory"]

FORMULA_STRINGS: Dict[str, str] = {
    item["name"]: item["formula"].replace("{measure}", "marker").replace("*", "x")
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

def load_data() -> pd.DataFrame:
    """
    Load the unified gaze state-epoch probe dataset.

    Returns
    -------
    pd.DataFrame
        Probe-level data with state-window gaze markers and covariates.
    """
    assert os.path.exists(INPUT_DATA), (
        f"State-epoch dataset not found: {INPUT_DATA}\n"
        "Run 00_prepare_gaze_dataset.py first."
    )
    df = pd.read_csv(INPUT_DATA)

    df["treatment"] = pd.Categorical(
        df["treatment"], categories=["Placebo", "Methylphenidate"]
    )
    other_states = [s for s in KEY_MENTAL_STATES if s != "on-task"]
    df["probe_response"] = pd.Categorical(
        df["probe_response"], categories=["on-task"] + other_states
    )
    print(
        f"   Loaded {len(df)} probes, {df['ID'].nunique()} subjects "
        f"[STATE EPOCH source]"
    )
    return df


# === STATISTICAL ANALYSIS ====================================================

def run_lmm_for_markers(
    df: pd.DataFrame,
    markers: List[Dict],
    stats_out_dir: str,
    label: str,
) -> pd.DataFrame:
    """
    Fit stepped LMMs (M0 → M1 → M2) for a list of gaze markers.

    Parameters
    ----------
    df : pd.DataFrame
        Unified state-epoch probe-level data.
    markers : List[Dict]
        Marker definitions with ``name`` and ``label`` keys.
    stats_out_dir : str
        Directory where CSV results are saved.
    label : str
        Human-readable label (``"confirmatory"`` or ``"exploratory"``).

    Returns
    -------
    pd.DataFrame
        Stacked stepped results for all markers.
    """
    all_results: List[pd.DataFrame] = []
    all_comparisons: List[pd.DataFrame] = []

    for marker in markers:
        measure = marker["name"]
        if measure not in df.columns:
            print(f"   [SKIP] {measure} - column not in dataset")
            continue

        n_valid = int(df[measure].notna().sum())
        if n_valid < 20:
            print(f"   [SKIP] {measure} - only {n_valid} non-null rows")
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
            results["marker_label"] = marker["label"]
            results["analysis_type"] = label
            all_results.append(results)

        if len(comparison) > 0:
            comparison["measure"] = measure
            comparison["marker_label"] = marker["label"]
            comparison["analysis_type"] = label
            all_comparisons.append(comparison)

    if not all_results:
        return pd.DataFrame()

    combined = pd.concat(all_results, ignore_index=True)
    combined.to_csv(
        os.path.join(stats_out_dir, f"{label}_stepped_results.csv"), index=False
    )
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
    """
    Create stepped forest plots (M0 / M1 / M2) for each marker.

    Parameters
    ----------
    results : pd.DataFrame
        Stacked stepped LMM results.
    stats_out_dir : str
        Directory containing the LRT comparison CSV.
    fig_out_dir : str
        Output directory for figures.
    analysis_name : str
        ``"confirmatory"`` or ``"exploratory"`` (used for filenames / titles).
    """
    if results.empty:
        return

    lrt_path = os.path.join(stats_out_dir, f"{analysis_name}_model_comparison_lrt.csv")
    lrt_df = pd.read_csv(lrt_path) if os.path.exists(lrt_path) else pd.DataFrame()

    for measure in results["measure"].unique():
        measure_results = results[results["measure"] == measure].copy()
        measure_lrt = (
            lrt_df[lrt_df["measure"] == measure].copy()
            if not lrt_df.empty and "measure" in lrt_df.columns
            else pd.DataFrame()
        )
        label = measure_results["marker_label"].iloc[0]
        title_prefix = (
            "Gaze [STATE EPOCH]"
            if analysis_name == "confirmatory"
            else "Gaze [STATE EPOCH — EXPLORATORY]"
        )
        fig = create_stepped_forest_plot(
            measure_results,
            title=f"{title_prefix}: {label}",
            lrt_results=measure_lrt,
            formula_strings=FORMULA_STRINGS,
        )
        if fig:
            save_figure(fig, os.path.join(fig_out_dir, f"forest_{measure}"))
            plt.close(fig)
            print(f"   v Forest plot: {label}")


# === VISUALIZATION — RAINCLOUD PLOTS =========================================

def create_raincloud_plots(
    df: pd.DataFrame,
    measure: str,
    label: str,
    fig_out_dir: str,
    analysis_name: str,
) -> None:
    """
    Create three raincloud plots: treatment, mental state, and interaction.

    Parameters
    ----------
    df : pd.DataFrame
        Probe-level data with state-window features.
    measure : str
        Column name of the dependent variable.
    label : str
        Human-readable label.
    fig_out_dir : str
        Directory where figures are saved.
    analysis_name : str
        ``"confirmatory"`` or ``"exploratory"``.
    """
    analysis_df = df[
        df["probe_response"].isin(KEY_MENTAL_STATES) & df[measure].notna()
    ].copy()

    if len(analysis_df) == 0:
        return

    title_tag = " [STATE EPOCH]" if analysis_name == "confirmatory" else " [STATE EPOCH — EXPLORATORY]"

    treatment_data = (
        analysis_df.groupby(["ID", "treatment"])[measure].mean().reset_index()
    )
    if len(treatment_data) > 0:
        fig, _ = create_raincloud_plot(
            data=treatment_data,
            x="treatment",
            y=measure,
            hue=None,
            title=f"{label}{title_tag} — Treatment Effect",
            ylabel=label,
            xlabel="Treatment",
            save_path=os.path.join(fig_out_dir, f"{measure}_treatment"),
        )
        plt.close(fig)

    mental_state_data = (
        analysis_df.groupby(["ID", "probe_response"])[measure].mean().reset_index()
    )
    mental_state_data["probe_response"] = pd.Categorical(
        mental_state_data["probe_response"],
        categories=PROBE_RESPONSE_ORDER,
        ordered=True,
    )
    mental_state_data = mental_state_data.sort_values("probe_response")

    if len(mental_state_data) > 0:
        fig, _ = create_raincloud_plot(
            data=mental_state_data,
            x="probe_response",
            y=measure,
            hue=None,
            title=f"{label}{title_tag} — Mental State Effect",
            ylabel=label,
            xlabel="Mental State",
            save_path=os.path.join(fig_out_dir, f"{measure}_mental_state"),
        )
        plt.close(fig)

    interaction_data = (
        analysis_df.groupby(["ID", "treatment", "probe_response"])[measure]
        .mean()
        .reset_index()
    )
    interaction_data["probe_response"] = pd.Categorical(
        interaction_data["probe_response"],
        categories=PROBE_RESPONSE_ORDER,
        ordered=True,
    )
    interaction_data = interaction_data.sort_values("probe_response")

    if len(interaction_data) > 0:
        fig, _ = create_raincloud_plot(
            data=interaction_data,
            x="probe_response",
            y=measure,
            hue="treatment",
            title=f"{label}{title_tag} — Treatment × Mental State",
            ylabel=label,
            xlabel="Mental State",
            palette=TREATMENT_PALETTE,
            save_path=os.path.join(fig_out_dir, f"{measure}_interaction"),
        )
        plt.close(fig)


# === REPORTING ===============================================================

def print_significant_effects(results: pd.DataFrame, label: str) -> None:
    """
    Print significant effects to stdout for quick inspection.

    Excludes intercepts. Uses FDR-corrected p-values where available.

    Parameters
    ----------
    results : pd.DataFrame
        Stacked stepped LMM results.
    label : str
        Analysis label (``"confirmatory"`` or ``"exploratory"``).
    """
    if results.empty:
        return

    pval_col = "pvalue_corrected" if "pvalue_corrected" in results.columns else "pvalue"
    not_intercept = results["effect_type"] != "intercept"
    sig = results[not_intercept & (results[pval_col].fillna(1.0) < CORRECTION_ALPHA)]

    if sig.empty:
        print(f"\n   No significant effects ({label}).")
        return

    print(f"\n   Significant effects ({label}, FDR-corrected p < {CORRECTION_ALPHA}):")
    for _, row in sig.iterrows():
        print(
            f"     {row['measure']} [{row['model']}] "
            f"{row['coefficient']}: beta={row['estimate']:.3f}, "
            f"p={row[pval_col]:.4f}"
        )


# === MAIN ====================================================================

def main() -> None:
    """Run the gaze state-epoch LMM analysis pipeline."""
    print("=" * 80)
    print("02 - GAZE STATE-EPOCH LMM ANALYSIS")
    print("=" * 80)

    for d in [CONF_DIR, CONF_FIG_DIR, CONF_STATS_DIR,
              EXPL_DIR, EXPL_FIG_DIR, EXPL_STATS_DIR]:
        os.makedirs(d, exist_ok=True)

    print("\nLoading state-epoch gaze dataset...")
    df = load_data()

    # -- CONFIRMATORY ANALYSIS --------------------------------------------------
    print("\n" + "-" * 60)
    print("CONFIRMATORY ANALYSIS [STATE EPOCH] (pre-registered adaptation, H3)")
    print("-" * 60)

    conf_results = run_lmm_for_markers(
        df, CONFIRMATORY_MARKERS, CONF_STATS_DIR, label="confirmatory"
    )

    if not conf_results.empty:
        print("\nGenerating confirmatory forest plots...")
        create_forest_plots(conf_results, CONF_STATS_DIR, CONF_FIG_DIR, "confirmatory")

        print("\nGenerating confirmatory raincloud plots...")
        for marker in CONFIRMATORY_MARKERS:
            measure = marker["name"]
            if measure in df.columns and df[measure].notna().sum() >= 20:
                create_raincloud_plots(
                    df, measure, marker["label"], CONF_FIG_DIR, "confirmatory"
                )
                print(f"   v Raincloud: {marker['label']}")

        print_significant_effects(conf_results, "confirmatory")

        print("\nGenerating combined horizontal LMM plots (confirmatory)...")
        _lrt_c_path = os.path.join(CONF_STATS_DIR, "confirmatory_model_comparison_lrt.csv")
        _lrt_c = pd.read_csv(_lrt_c_path) if os.path.exists(_lrt_c_path) else pd.DataFrame()
        def _winner_c(meas: str) -> str:
            if _lrt_c.empty or "comparison" not in _lrt_c.columns:
                return "M1_additive"
            m2 = _lrt_c[(_lrt_c["measure"] == meas) & (_lrt_c["comparison"] == "M2_vs_M1")]
            if not m2.empty and bool(m2.iloc[0].get("significant", False)):
                return "M2_interaction"
            return "M1_additive"
        for marker in CONFIRMATORY_MARKERS:
            measure = marker["name"]
            if measure not in df.columns or conf_results.empty:
                continue
            fig = create_combined_horizontal_lmm_plot(
                data=df, lmm_results=conf_results, measure=measure,
                measure_label=marker["label"],
                model="M1_additive", winning_model=_winner_c(measure),
                state_order=KEY_MENTAL_STATES, reference_state="on-task",
                save_path=os.path.join(CONF_FIG_DIR, f"combined_horizontal_{measure}"),
            )
            plt.close(fig)
            print(f"   v Combined horizontal: {marker['label']} (winner: {_winner_c(measure)})")

    # -- EXPLORATORY ANALYSIS ---------------------------------------------------
    print("\n" + "-" * 60)
    print("EXPLORATORY ANALYSIS [STATE EPOCH] (post-hoc — hypothesis-generating)")
    print("-" * 60)

    expl_results = run_lmm_for_markers(
        df, EXPLORATORY_MARKERS, EXPL_STATS_DIR, label="exploratory"
    )

    if not expl_results.empty:
        print("\nGenerating exploratory forest plots...")
        create_forest_plots(expl_results, EXPL_STATS_DIR, EXPL_FIG_DIR, "exploratory")

        print("\nGenerating exploratory raincloud plots...")
        for marker in EXPLORATORY_MARKERS:
            measure = marker["name"]
            if measure in df.columns and df[measure].notna().sum() >= 20:
                create_raincloud_plots(
                    df, measure, marker["label"], EXPL_FIG_DIR, "exploratory"
                )
                print(f"   v Raincloud: {marker['label']}")

        print_significant_effects(expl_results, "exploratory")

        print("\nGenerating combined horizontal LMM plots (exploratory)...")
        _lrt_e_path = os.path.join(EXPL_STATS_DIR, "exploratory_model_comparison_lrt.csv")
        _lrt_e = pd.read_csv(_lrt_e_path) if os.path.exists(_lrt_e_path) else pd.DataFrame()
        def _winner_e(meas: str) -> str:
            if _lrt_e.empty or "comparison" not in _lrt_e.columns:
                return "M1_additive"
            m2 = _lrt_e[(_lrt_e["measure"] == meas) & (_lrt_e["comparison"] == "M2_vs_M1")]
            if not m2.empty and bool(m2.iloc[0].get("significant", False)):
                return "M2_interaction"
            return "M1_additive"
        for marker in EXPLORATORY_MARKERS:
            measure = marker["name"]
            if measure not in df.columns or expl_results.empty:
                continue
            fig = create_combined_horizontal_lmm_plot(
                data=df, lmm_results=expl_results, measure=measure,
                measure_label=marker["label"],
                model="M1_additive", winning_model=_winner_e(measure),
                state_order=KEY_MENTAL_STATES, reference_state="on-task",
                save_path=os.path.join(EXPL_FIG_DIR, f"combined_horizontal_{measure}"),
            )
            plt.close(fig)
            print(f"   v Combined horizontal: {marker['label']} (winner: {_winner_e(measure)})")

    print("\n" + "=" * 80)
    print("v GAZE STATE-EPOCH LMM ANALYSIS COMPLETE")
    print(f"  Confirmatory outputs: {CONF_DIR}")
    print(f"  Exploratory outputs:  {EXPL_DIR}")
    print("=" * 80)


def generate_combined_plots() -> None:
    """Generate combined horizontal LMM plots from already-saved LMM results.

    Reads confirmatory and exploratory stepped_results CSVs without re-fitting
    any model.  Safe to call after the full pipeline has run on the cluster.
    """
    df = pd.read_csv(INPUT_DATA)

    def _winner_from_lrt(lrt_path: str, meas: str) -> str:
        if not os.path.exists(lrt_path):
            return "M1_additive"
        lrt = pd.read_csv(lrt_path)
        if "comparison" not in lrt.columns:
            return "M1_additive"
        m2 = lrt[(lrt["measure"] == meas) & (lrt["comparison"] == "M2_vs_M1")]
        if not m2.empty and bool(m2.iloc[0].get("significant", False)):
            return "M2_interaction"
        return "M1_additive"

    # ── Confirmatory ──────────────────────────────────────────────────────────
    conf_csv = os.path.join(CONF_STATS_DIR, "confirmatory_stepped_results.csv")
    if os.path.exists(conf_csv):
        conf_results = pd.read_csv(conf_csv)
        lrt_c = os.path.join(CONF_STATS_DIR, "confirmatory_model_comparison_lrt.csv")
        print("Generating combined horizontal LMM plots (confirmatory)...")
        for marker in CONFIRMATORY_MARKERS:
            measure = marker["name"]
            if measure not in df.columns:
                continue
            wm = _winner_from_lrt(lrt_c, measure)
            fig = create_combined_horizontal_lmm_plot(
                data=df, lmm_results=conf_results, measure=measure,
                measure_label=marker["label"],
                model="M1_additive", winning_model=wm,
                state_order=KEY_MENTAL_STATES, reference_state="on-task",
                save_path=os.path.join(CONF_FIG_DIR, f"combined_horizontal_{measure}"),
            )
            plt.close(fig)
            print(f"  v {marker['label']} (winner: {wm})")

    # ── Exploratory ───────────────────────────────────────────────────────────
    expl_csv = os.path.join(EXPL_STATS_DIR, "exploratory_stepped_results.csv")
    if os.path.exists(expl_csv) and EXPLORATORY_MARKERS:
        expl_results = pd.read_csv(expl_csv)
        lrt_e = os.path.join(EXPL_STATS_DIR, "exploratory_model_comparison_lrt.csv")
        print("Generating combined horizontal LMM plots (exploratory)...")
        for marker in EXPLORATORY_MARKERS:
            measure = marker["name"]
            if measure not in df.columns:
                continue
            wm = _winner_from_lrt(lrt_e, measure)
            fig = create_combined_horizontal_lmm_plot(
                data=df, lmm_results=expl_results, measure=measure,
                measure_label=marker["label"],
                model="M1_additive", winning_model=wm,
                state_order=KEY_MENTAL_STATES, reference_state="on-task",
                save_path=os.path.join(EXPL_FIG_DIR, f"combined_horizontal_{measure}"),
            )
            plt.close(fig)
            print(f"  v {marker['label']} (winner: {wm})")

    print("v Combined plots done.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--plots-only", action="store_true",
                        help="Skip LMM fitting; regenerate combined plots from saved results.")
    args = parser.parse_args()
    if args.plots_only:
        generate_combined_plots()
    else:
        main()
