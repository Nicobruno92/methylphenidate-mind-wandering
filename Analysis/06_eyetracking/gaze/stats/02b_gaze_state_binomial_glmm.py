#!/usr/bin/env python3
"""
02b - Gaze State-Epoch: Beta-Binomial GLMM (glmmTMB, logit link)
===============================================================

Model for ``fixation_location_rate``, a proportion of fixations landing inside
the Kanizsa ROI. Instead of the Gaussian LMM on the rate (02_gaze_state_lmm.py),
this fits a **beta-binomial GLMM with a logit link** on successes/trials:

    fixation_location_rate: cbind(fixation_aoi_n, fixation_n - fixation_aoi_n) ~ ...

so each probe is weighted by how many fixations it actually contributed.

Beta-binomial (not plain binomial): consecutive fixations inside a 12 s state
window are strongly autocorrelated, so a plain binomial GLMM is ~5.9x
overdispersed and manufactured a spurious MPH effect + winning interaction.
The beta-binomial dispersion parameter absorbs that; the effect and
interaction then vanish, matching the Gaussian LMM sensitivity. The marker is
~90% ceiling and carries no interpretable effect. See
reports/review_gaze_fixation_location_rate_2026-09-09.md.

Division of labour
-------------------
- This Python script builds the per-probe count table directly from the
  state-epoch dataset (fixation_aoi_n / fixation_n are already integer
  counts — no reconstruction needed, unlike the error-markers pipeline),
  then orchestrates the R fitter and draws forest + combined plots with the
  shared project plotting code.
- ``02b_gaze_state_binomial_glmm.R`` fits the stepped beta-binomial GLMMs
  (``glmmTMB``, family = betabinomial) and writes the result CSVs. The
  filename keeps the ``binomial`` stem (beta-binomial is a binomial family;
  renaming would break run scripts / imports / PAPER_PIPELINE_REPORT refs).

Outputs (under Analysis/06_eyetracking/gaze/stats/outputs/03_state_confirmatory/
directly — PRIMARY model for fixation_location_rate; the Gaussian LMM's
sensitivity outputs live in 03_state_confirmatory/lmm_gaussian/ instead,
2026-08-31 restructure):
    stats/gaze_counts.csv               per-probe success/trial counts
    stats/lmm_stepped_results.csv       stepped beta-binomial GLMM coefficients (logit scale)
    stats/model_comparison_lrt.csv      LRT model comparison
    figures/forest_<measure>_stepped.*  forest plot
    figures/combined_horizontal_<measure>.*  combined raincloud + forest plot

Run:
    conda activate plots        # carries glmmTMB
    python Analysis/06_eyetracking/gaze/stats/02b_gaze_state_binomial_glmm.py
"""

import os
import sys
import subprocess
import importlib.util
from pathlib import Path
from typing import List

import pandas as pd
import matplotlib.pyplot as plt
import yaml

_STATS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT: str = str(_STATS_DIR.parents[3])

sys.path.insert(0, os.path.join(PROJECT_ROOT, "Analysis", "05_behavioral"))

from utils import (  # noqa: E402
    create_stepped_forest_plot,
    create_combined_horizontal_lmm_plot,
    save_figure,
)

# === CONFIGURATION ===========================================================

_CFG_PATH = _STATS_DIR / "config.yaml"
with open(_CFG_PATH) as _f:
    _CFG = yaml.safe_load(_f)

_GLMM_CFG = _CFG["statistics"]["gaze_binomial_glmm"]
MARKERS: List[dict] = list(_GLMM_CFG["markers"])
KEY_MENTAL_STATES: List[str] = _CFG["key_mental_states"]

_OUT_CFG = _CFG["output"]["gaze_state_binomial_glmm"]
BASE_DIR: str = os.path.join(PROJECT_ROOT, _OUT_CFG["dir"])
STATS_DIR: str = os.path.join(PROJECT_ROOT, _OUT_CFG["stats"])
FIGURES_DIR: str = os.path.join(PROJECT_ROOT, _OUT_CFG["figures"])
COUNTS_CSV: str = os.path.join(STATS_DIR, "gaze_counts.csv")
RESULTS_CSV: str = os.path.join(STATS_DIR, "lmm_stepped_results.csv")
LRT_CSV: str = os.path.join(STATS_DIR, "model_comparison_lrt.csv")

R_SCRIPT: str = os.path.join(_STATS_DIR, "02b_gaze_state_binomial_glmm.R")

# Rscript from the SAME conda env as this interpreter (the `plots` env, which
# carries glmmTMB). A bare "Rscript" on this cluster's interactive PATH
# resolves to a contaminated env whose R lacks glmmTMB — see
# ~/.claude skill conda-envs-reference. Falls back to PATH if not co-located.
_RSCRIPT: str = os.path.join(os.path.dirname(sys.executable), "Rscript")
if not os.path.exists(_RSCRIPT):
    _RSCRIPT = "Rscript"

_MARKER_LABELS = {"fixation_location_rate": "Fixation Location Rate"}

# Reuse 02_gaze_state_lmm.py's load_data() (same source dataset, same
# treatment/probe_response categorical setup) without a circular import.
_SPEC = importlib.util.spec_from_file_location(
    "gaze_state_lmm_02",
    os.path.join(_STATS_DIR, "02_gaze_state_lmm.py"),
)
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)
load_data = _MOD.load_data


# === COUNT TABLE ==============================================================

def build_count_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build the per-probe success/trial count table for the gaze beta-binomial GLMM.

    ``fixation_aoi_n`` (successes) and ``fixation_n`` (trials) already exist
    as integer counts in the state-epoch dataset — no reconstruction from a
    rate is needed (unlike the error-markers pipeline, which only stores the
    rate). ``fixation_location_rate`` itself is kept for the combined plot's
    raincloud panel.

    Parameters
    ----------
    df : pd.DataFrame
        State-epoch probe-level gaze data (output of ``load_data()``).

    Returns
    -------
    pd.DataFrame
        Rows with non-null ``fixation_n``/``fixation_aoi_n``, both cast to int.
    """
    needed = ["fixation_aoi_n", "fixation_n", "fixation_location_rate"]
    counts = df.dropna(subset=needed).copy()
    counts["fixation_aoi_n"] = counts["fixation_aoi_n"].astype(int)
    counts["fixation_n"] = counts["fixation_n"].astype(int)
    return counts


# === PLOTTING ==================================================================

def make_forest_and_combined_plots(counts: pd.DataFrame) -> None:
    """Draw the stepped forest plot and combined horizontal plot."""
    results = pd.read_csv(RESULTS_CSV)
    lrt = pd.read_csv(LRT_CSV) if os.path.exists(LRT_CSV) else pd.DataFrame()

    def _winner(meas: str) -> str:
        if lrt.empty or "comparison" not in lrt.columns:
            return "M1_additive"
        m2 = lrt[(lrt["measure"] == meas) & (lrt["comparison"] == "M2_vs_M1")]
        if not m2.empty and bool(m2.iloc[0].get("significant", False)):
            return "M2_interaction"
        return "M1_additive"

    for marker in MARKERS:
        measure = marker["name"]
        measure_data = results[results["measure"] == measure].copy()
        if measure_data.empty:
            continue
        measure_lrt = (lrt[lrt["measure"] == measure].copy()
                       if not lrt.empty and "measure" in lrt.columns
                       else pd.DataFrame())
        fig = create_stepped_forest_plot(
            measure_data,
            f"Gaze [STATE EPOCH] — Beta-Binomial GLMM (logit): "
            f"{_MARKER_LABELS.get(measure, measure)} — Model Comparison",
            lrt_results=measure_lrt,
        )
        if fig:
            save_figure(fig, os.path.join(FIGURES_DIR, f"forest_{measure}_stepped"))
            plt.close(fig)
            print(f"  ✓ Forest plot: {measure}")

        combined = create_combined_horizontal_lmm_plot(
            data=counts, lmm_results=results, measure=measure,
            measure_label=_MARKER_LABELS.get(measure, measure),
            model="M1_additive", winning_model=_winner(measure),
            state_order=KEY_MENTAL_STATES, reference_state="on-task",
            forest_xlabel="GLMM coefficient (log-odds)",
            save_path=os.path.join(FIGURES_DIR, f"combined_horizontal_{measure}"),
        )
        plt.close(combined)
        print(f"  ✓ Combined horizontal: {measure} (winner: {_winner(measure)})")


# === MAIN ======================================================================

def main() -> None:
    """Build counts, fit beta-binomial GLMMs in R, then plot."""
    print("=" * 80)
    print("GAZE STATE-EPOCH — BETA-BINOMIAL GLMM (glmmTMB, logit link)")
    print("=" * 80)

    os.makedirs(STATS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    df = load_data()
    counts = build_count_table(df)
    counts.to_csv(COUNTS_CSV, index=False)
    print(f"  {len(counts)} probe-level count rows -> {COUNTS_CSV}")
    print(f"  marginal fixation_location_rate = "
          f"{counts['fixation_aoi_n'].sum() / counts['fixation_n'].sum():.4f}")

    print("\nFitting beta-binomial GLMMs in R (glmmTMB)...")
    subprocess.run([_RSCRIPT, R_SCRIPT, STATS_DIR], check=True)

    print("\nGenerating forest + combined plots...")
    make_forest_and_combined_plots(counts)

    print("\n" + "=" * 80)
    print(f"✓ DONE — outputs in {BASE_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    main()
