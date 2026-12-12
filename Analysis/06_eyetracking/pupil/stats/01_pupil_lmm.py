#!/usr/bin/env python3
"""
01 — Pupil LMM Analysis
=======================

Pre-registered statistical analysis of pupillometry markers using Linear
Mixed Models (LMM).

Hypothesis (pre-registration §Hypothesis 3)
-------------------------------------------
Methylphenidate induces changes in pupillometry markers associated with
task-unrelated thoughts. Each marker is tested with an interaction model:

    marker ~ treatment × mental_state + task + (1 | participant)

Model stepping (M0 → M1 → M2) with LRT comparisons:
  M0: marker_norm ~ treatment + task
  M1: marker_norm ~ treatment + mental_state + task
  M2: marker_norm ~ treatment * mental_state + task

Reference categories: Placebo (treatment), on-task (mental_state).

Confirmatory markers (pre-registered)
--------------------------------------
  - bpd_baseline_px  : Baseline (tonic) Pupil Diameter
  - epd_mean         : Evoked (phasic) Pupil Diameter — mean over 5 trials
  - blink_rate_per_min: Blink Rate per minute
  - blink_duration_ms: Mean Blink Duration

Exploratory markers (flagged as post-hoc)
------------------------------------------
  - epd_std          : EPD variability across the 5 pre-probe epochs

Outputs
-------
Analysis/06_eyetracking/pupil/stats/outputs/01_pupil_lmm/
  figures/   — forest plots + raincloud plots (PNG + SVG)
  stats/     — stepped_results.csv, model_comparison_lrt.csv

Usage
-----
    conda activate eyetracking
    python Analysis/06_eyetracking/pupil/stats/01_pupil_lmm.py
"""

import os
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import pandas as pd
import yaml

# === PROJECT ROOT ============================================================
# Navigate 4 levels up: stats/ → pupil/ → eyetracking/ → Analysis/ → root

_STATS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT: str = str(_STATS_DIR.parents[3])

# Shared stats + plotting utilities from the behavioral pipeline.
# sys.path manipulation must precede this import — noqa E402 is intentional.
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

# Paths
PROCESSED_DIR: str = os.path.join(PROJECT_ROOT, _CFG["project"]["processed_dir"])
INPUT_DATA: str = os.path.join(PROCESSED_DIR, "unified_probe_data.csv")

OUTPUT_DIR: str = os.path.join(PROJECT_ROOT, _CFG["output"]["pupil_lmm"]["dir"])
FIGURES_DIR: str = os.path.join(PROJECT_ROOT, _CFG["output"]["pupil_lmm"]["figures"])
STATS_DIR: str = os.path.join(PROJECT_ROOT, _CFG["output"]["pupil_lmm"]["stats"])

EXPLORATORY_DIR: str = os.path.join(PROJECT_ROOT, _CFG["output"]["pupil_exploratory"]["dir"])
EXPLORATORY_FIG_DIR: str = os.path.join(PROJECT_ROOT, _CFG["output"]["pupil_exploratory"]["figures"])
EXPLORATORY_STATS_DIR: str = os.path.join(PROJECT_ROOT, _CFG["output"]["pupil_exploratory"]["stats"])

# Mental states
KEY_MENTAL_STATES: List[str] = _CFG["key_mental_states"]
PROBE_RESPONSE_ORDER: List[str] = _CFG["probe_response_order"]

# LMM config (passed to run_stepped_lmm from behavioral utils). Inject
# key_mental_states so the fitter is decoupled from behavioral.utils.config
# (each pipeline owns its list).
LMM_CONFIG: Dict = {**_CFG["statistics"]["pupil_lmm"], "key_mental_states": KEY_MENTAL_STATES}

# Marker definitions
CONFIRMATORY_MARKERS: List[Dict] = _CFG["markers"]["confirmatory"]
EXPLORATORY_MARKERS: List[Dict] = _CFG["markers"]["exploratory"]

# Canonical formulas for the stepped forest plot panel titles — derived from the
# same YAML list the fitter consumes, so panel titles can never drift from the
# formulas actually fitted. {measure} is replaced with "marker" for display.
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

def load_data(input_path: str | None = None) -> pd.DataFrame:
    """
    Load the unified pupil probe dataset prepared by 00_prepare_pupil_dataset.py.

    Parameters
    ----------
    input_path : str or None
        Path to the unified probe data CSV.  When ``None`` falls back to the
        legacy ``INPUT_DATA`` location (no variant suffix).

    Returns
    -------
    pd.DataFrame
        Probe-level data with all pupil markers and covariates.
    """
    path = input_path or INPUT_DATA
    assert os.path.exists(path), (
        f"Unified dataset not found: {path}\n"
        "Run 00_prepare_pupil_dataset.py first."
    )
    df = pd.read_csv(path)

    # Enforce Placebo as the treatment reference (pre-registration)
    df["treatment"] = pd.Categorical(
        df["treatment"],
        categories=["Placebo", "Methylphenidate"],
    )

    # Enforce on-task as the mental state reference (pre-registration)
    other_states = [s for s in KEY_MENTAL_STATES if s != "on-task"]
    df["probe_response"] = pd.Categorical(
        df["probe_response"],
        categories=["on-task"] + other_states,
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
    """
    Fit stepped LMMs (M0 → M1 → M2) for a list of pupil markers.

    Parameters
    ----------
    df : pd.DataFrame
        Unified probe-level data.
    markers : List[Dict]
        List of marker definitions with ``name`` and ``label`` keys.
    stats_out_dir : str
        Directory where CSV results are saved.
    label : str
        Human-readable label for console output (e.g., "confirmatory").

    Returns
    -------
    pd.DataFrame
        Stacked stepped results for all markers.
    """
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

    # Save per-label CSVs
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
        Stacked stepped LMM results for all markers.
    stats_out_dir : str
        Directory containing the LRT comparison CSV.
    fig_out_dir : str
        Directory where figures are saved.
    analysis_name : str
        Label for the plot title prefix.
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
        fig = create_stepped_forest_plot(
            measure_results,
            title=f"Pupil {analysis_name.capitalize()}: {label}",
            lrt_results=measure_lrt,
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
    """
    Create three raincloud plots for a pupil marker: treatment effect,
    mental state effect, and their interaction.

    Parameters
    ----------
    df : pd.DataFrame
        Probe-level data.
    measure : str
        Column name of the dependent variable.
    label : str
        Human-readable label for plot titles and axis.
    fig_out_dir : str
        Directory where figures are saved.
    """
    # Restrict to key mental states and valid values
    analysis_df = df[
        df["probe_response"].isin(KEY_MENTAL_STATES) & df[measure].notna()
    ].copy()

    if len(analysis_df) == 0:
        return

    # --- 1. Treatment effect (averaged across mental states per subject) ---
    treatment_data = (
        analysis_df.groupby(["ID", "treatment"])[measure].mean().reset_index()
    )
    if len(treatment_data) > 0:
        fig, _ = create_raincloud_plot(
            data=treatment_data,
            x="treatment",
            y=measure,
            hue=None,
            title=f"{label} — Treatment Effect",
            ylabel=label,
            xlabel="Treatment",
            save_path=os.path.join(fig_out_dir, f"{measure}_treatment"),
        )
        plt.close(fig)

    # --- 2. Mental state effect (averaged across treatments per subject) ---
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
            title=f"{label} — Mental State Effect",
            ylabel=label,
            xlabel="Mental State",
            save_path=os.path.join(fig_out_dir, f"{measure}_mental_state"),
        )
        plt.close(fig)

    # --- 3. Interaction: treatment × mental state ---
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
            title=f"{label} — Treatment × Mental State",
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

    Excludes intercepts. Uses FDR-corrected p-values where available,
    falling back to uncorrected p-values.

    Parameters
    ----------
    results : pd.DataFrame
        Stacked stepped LMM results.
    label : str
        Analysis label (e.g., "confirmatory", "exploratory").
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
            f"{row['coefficient']}: β={row['estimate']:.3f}, "
            f"p={row[pval_col]:.4f}"
        )


# === MAIN ====================================================================

def _paths_for_variant(variant_name: str | None) -> Dict[str, str]:
    """Compute variant-tagged input/output paths.

    The variant suffix is inserted at the per-stage root directory level so
    the entire output tree for a variant lives in a single sibling folder
    (e.g. ``01_pupil_lmm_preregistered/{stats,figures}``).  ``variant_name=
    None`` returns the legacy paths unchanged.
    """
    if not variant_name:
        return {
            "input":           INPUT_DATA,
            "output_dir":      OUTPUT_DIR,
            "figures_dir":     FIGURES_DIR,
            "stats_dir":       STATS_DIR,
            "exploratory_dir": EXPLORATORY_DIR,
            "exploratory_fig": EXPLORATORY_FIG_DIR,
            "exploratory_st":  EXPLORATORY_STATS_DIR,
        }

    def _retag(p: str, base: str) -> str:
        # Replace the first occurrence of `base` with `base_{variant_name}`,
        # so child paths land inside the variant-tagged root.
        return p.replace(base, f"{base}_{variant_name}", 1)

    base_lmm  = _CFG["output"]["pupil_lmm"]["dir"]      # …/01_pupil_lmm
    base_expl = _CFG["output"]["pupil_exploratory"]["dir"]  # …/02_exploratory
    return {
        "input":           os.path.join(PROCESSED_DIR,
                                        f"unified_probe_data_{variant_name}.csv"),
        "output_dir":      _retag(OUTPUT_DIR,           base_lmm),
        "figures_dir":     _retag(FIGURES_DIR,          base_lmm),
        "stats_dir":       _retag(STATS_DIR,            base_lmm),
        "exploratory_dir": _retag(EXPLORATORY_DIR,      base_expl),
        "exploratory_fig": _retag(EXPLORATORY_FIG_DIR,  base_expl),
        "exploratory_st":  _retag(EXPLORATORY_STATS_DIR, base_expl),
    }


def _run_variant(variant_name: str | None) -> None:
    """Run the LMM pipeline for a single variant."""
    paths = _paths_for_variant(variant_name)
    label = variant_name or "(legacy / no variant)"
    print("\n" + "=" * 80)
    print(f"  VARIANT: {label}")
    print("=" * 80)

    for d in [paths["output_dir"], paths["figures_dir"], paths["stats_dir"],
              paths["exploratory_dir"], paths["exploratory_fig"],
              paths["exploratory_st"]]:
        os.makedirs(d, exist_ok=True)

    print("\nLoading unified pupil dataset...")
    df = load_data(paths["input"])

    # ── CONFIRMATORY ANALYSIS ────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("CONFIRMATORY ANALYSIS (pre-registered)")
    print("─" * 60)

    conf_results = run_lmm_for_markers(
        df, CONFIRMATORY_MARKERS, paths["stats_dir"], label="confirmatory"
    )

    if not conf_results.empty:
        print("\nGenerating confirmatory forest plots...")
        create_forest_plots(conf_results, paths["stats_dir"],
                            paths["figures_dir"], "confirmatory")

        print("\nGenerating confirmatory raincloud plots...")
        for marker in CONFIRMATORY_MARKERS:
            measure = marker["name"]
            if measure in df.columns and df[measure].notna().sum() >= 20:
                create_raincloud_plots(df, measure, marker["label"],
                                       paths["figures_dir"])
                print(f"   ✓ Raincloud: {marker['label']}")

        print_significant_effects(conf_results, "confirmatory")

        print("\nGenerating combined horizontal LMM plots (confirmatory)...")
        _lrt_path = os.path.join(paths["stats_dir"], "confirmatory_model_comparison_lrt.csv")
        _lrt = pd.read_csv(_lrt_path) if os.path.exists(_lrt_path) else pd.DataFrame()
        def _winner(meas):
            if _lrt.empty or "comparison" not in _lrt.columns:
                return "M1_additive"
            m2 = _lrt[(_lrt["measure"] == meas) & (_lrt["comparison"] == "M2_vs_M1")]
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
                model="M1_additive", winning_model=_winner(measure),
                state_order=KEY_MENTAL_STATES, reference_state="on-task",
                save_path=os.path.join(
                    paths["figures_dir"], f"combined_horizontal_{measure}"
                ),
            )
            plt.close(fig)
            print(f"   ✓ Combined horizontal: {marker['label']} (winner: {_winner(measure)})")

    # ── EXPLORATORY ANALYSIS ─────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("EXPLORATORY ANALYSIS (post-hoc — treat as hypothesis-generating)")
    print("─" * 60)

    expl_results = run_lmm_for_markers(
        df, EXPLORATORY_MARKERS, paths["exploratory_st"], label="exploratory"
    )

    if not expl_results.empty:
        print("\nGenerating exploratory forest plots...")
        create_forest_plots(
            expl_results, paths["exploratory_st"], paths["exploratory_fig"],
            "exploratory"
        )

        print("\nGenerating exploratory raincloud plots...")
        for marker in EXPLORATORY_MARKERS:
            measure = marker["name"]
            if measure in df.columns and df[measure].notna().sum() >= 20:
                create_raincloud_plots(
                    df, measure, marker["label"], paths["exploratory_fig"]
                )
                print(f"   ✓ Raincloud: {marker['label']}")

        print_significant_effects(expl_results, "exploratory")

        print("\nGenerating combined horizontal LMM plots (exploratory)...")
        _lrt_e_path = os.path.join(paths["exploratory_st"], "exploratory_model_comparison_lrt.csv")
        _lrt_e = pd.read_csv(_lrt_e_path) if os.path.exists(_lrt_e_path) else pd.DataFrame()
        def _winner_e(meas):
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
                save_path=os.path.join(
                    paths["exploratory_fig"], f"combined_horizontal_{measure}"
                ),
            )
            plt.close(fig)
            print(f"   ✓ Combined horizontal: {marker['label']} (winner: {_winner_e(measure)})")

    print(f"\n  ✓ Variant complete  →  {paths['output_dir']}")


def generate_combined_plots(variant_name: str | None = None) -> None:
    """Generate combined horizontal LMM plots from already-saved results.

    Reads the stepped results CSVs produced by a previous run of the LMM
    pipeline and regenerates all combined_horizontal_{measure} figures without
    re-fitting any model.  Safe to call independently when the full pipeline
    was run on the cluster but plotting was interrupted.

    Parameters
    ----------
    variant_name : str or None
        Same variant selector used in ``_run_variant``.
    """
    paths = _paths_for_variant(variant_name)
    df = load_data(paths["input"])

    def _winner_from_lrt(lrt_path: str, meas: str) -> str:
        if not os.path.exists(lrt_path):
            return "M1_additive"
        _lrt = pd.read_csv(lrt_path)
        if "comparison" not in _lrt.columns:
            return "M1_additive"
        m2 = _lrt[(_lrt["measure"] == meas) & (_lrt["comparison"] == "M2_vs_M1")]
        if not m2.empty and bool(m2.iloc[0].get("significant", False)):
            return "M2_interaction"
        return "M1_additive"

    # ── Confirmatory ──────────────────────────────────────────────────────────
    conf_csv = os.path.join(paths["stats_dir"], "confirmatory_stepped_results.csv")
    if os.path.exists(conf_csv):
        conf_results = pd.read_csv(conf_csv)
        lrt_path = os.path.join(paths["stats_dir"], "confirmatory_model_comparison_lrt.csv")
        print("Generating combined horizontal LMM plots (confirmatory)...")
        for marker in CONFIRMATORY_MARKERS:
            measure = marker["name"]
            if measure not in df.columns:
                continue
            wm = _winner_from_lrt(lrt_path, measure)
            fig = create_combined_horizontal_lmm_plot(
                data=df, lmm_results=conf_results, measure=measure,
                measure_label=marker["label"],
                model="M1_additive", winning_model=wm,
                state_order=KEY_MENTAL_STATES, reference_state="on-task",
                save_path=os.path.join(paths["figures_dir"],
                                       f"combined_horizontal_{measure}"),
            )
            plt.close(fig)
            print(f"  ✓ {marker['label']} (winner: {wm})")

    # ── Exploratory ───────────────────────────────────────────────────────────
    expl_csv = os.path.join(paths["exploratory_st"], "exploratory_stepped_results.csv")
    if os.path.exists(expl_csv) and EXPLORATORY_MARKERS:
        expl_results = pd.read_csv(expl_csv)
        lrt_e_path = os.path.join(paths["exploratory_st"],
                                   "exploratory_model_comparison_lrt.csv")
        print("Generating combined horizontal LMM plots (exploratory)...")
        for marker in EXPLORATORY_MARKERS:
            measure = marker["name"]
            if measure not in df.columns:
                continue
            wm = _winner_from_lrt(lrt_e_path, measure)
            fig = create_combined_horizontal_lmm_plot(
                data=df, lmm_results=expl_results, measure=measure,
                measure_label=marker["label"],
                model="M1_additive", winning_model=wm,
                state_order=KEY_MENTAL_STATES, reference_state="on-task",
                save_path=os.path.join(paths["exploratory_fig"],
                                       f"combined_horizontal_{measure}"),
            )
            plt.close(fig)
            print(f"  ✓ {marker['label']} (winner: {wm})")

    print("✓ Combined plots done.")


def main() -> None:
    """Run the pupil LMM analysis pipeline for every configured variant."""
    print("=" * 80)
    print("01 — PUPIL LMM ANALYSIS")
    print("=" * 80)

    variants = _CFG.get("variants") or [{"name": None}]
    for variant in variants:
        _run_variant(variant.get("name"))

    print("\n" + "=" * 80)
    print("✓ PUPIL LMM ANALYSIS COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--plots-only", action="store_true",
                        help="Skip LMM fitting; regenerate combined plots from saved results.")
    args = parser.parse_args()

    if args.plots_only:
        variants = _CFG.get("variants") or [{"name": None}]
        for v in variants:
            generate_combined_plots(v.get("name"))
    else:
        main()
