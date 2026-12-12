#!/usr/bin/env bash
# Behavioural analyses behind the paper (H1, H2, H3 behavioural markers, supplement).
# Run from anywhere; requires the project environment (Python + R) to be active and
# data/processed/ inputs in place (see top-level README, "Data").
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

py() { echo "[py] $1"; python "$@"; }
rs() { echo "[R]  $1"; Rscript "$@"; }

py scripts/00_prepare_dataset.py
for n in 01_treatment_analysis 02_belief_analysis 03_depth_analysis; do
  rs scripts/$n.R; py scripts/$n.py
done
py scripts/05_rt_markers_analysis.py
py scripts/06_error_markers_analysis.py
py scripts/06d_error_markers_binomial_glmm.py   # binomial GLMM (primary for omission/commission)
py scripts/06c_error_markers_window_lmm.py      # pre-probe window sensitivity
py scripts/06h_error_markers_beta_trajectory.py
rs scripts/07_time_on_task_analysis.R; py scripts/07_time_on_task_analysis.py
py scripts/07b_time_on_task_performance_lmm.py
py scripts/07c_block_x_time_h1a_probe_summary.py
rs scripts/08_modality_analysis.R; py scripts/08_modality_analysis.py
py scripts/12_vtc_analysis.py
rs scripts/13_confidence_analysis.R; py scripts/13_confidence_analysis.py
rs scripts/14_perceived_drug_modulator.R; py scripts/14_perceived_drug_modulator.py
rs scripts/exploratory/01_exploratory_modulators.R; py scripts/exploratory/01_exploratory_modulators.py
py make_depth_confidence_summary.py
