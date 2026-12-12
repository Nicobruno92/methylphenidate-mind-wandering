#!/usr/bin/env bash
# Run from the repository root with the project environment already active
# (see ../../../requirements*.txt). Fails on the first error.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

python Analysis/06_eyetracking/pupil/stats/00_prepare_pupil_dataset.py
python Analysis/06_eyetracking/pupil/stats/01_pupil_lmm.py
python Analysis/06_eyetracking/pupil/stats/02_pupil_signal_plots.py
