#!/usr/bin/env bash
# Run from the repository root with the project environment already active
# (see ../../../requirements*.txt). Fails on the first error.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

python Analysis/06_eyetracking/gaze/stats/00_prepare_gaze_dataset.py
python Analysis/06_eyetracking/gaze/stats/02_gaze_state_lmm.py          # Gaussian LMM (primary: fixation_n, fixation_duration_mean)
python Analysis/06_eyetracking/gaze/stats/02b_gaze_state_binomial_glmm.py  # beta-binomial GLMM (primary: fixation_location_rate)
