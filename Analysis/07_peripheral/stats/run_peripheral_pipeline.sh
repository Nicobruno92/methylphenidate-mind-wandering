#!/usr/bin/env bash
# Run from the repository root with the project environment already active
# (see ../../../requirements*.txt). Fails on the first error.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

python Analysis/07_peripheral/stats/00_prepare_peripheral_dataset.py
python Analysis/07_peripheral/stats/01_peripheral_lmm.py
python Analysis/07_peripheral/stats/02_peripheral_signal_plots.py
