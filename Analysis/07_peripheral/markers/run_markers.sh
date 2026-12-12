#!/usr/bin/env bash
# Run from the repository root with the project environment already active
# (see ../../../requirements*.txt). Fails on the first error.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

# Per-recording ECG / EDA / respiration features (writes data/features/sub-*/ses-*/peripheral/),
# then merge them into data/features/peripheral/. On a cluster, split the first step per
# subject with --subjects (see feature_extraction.py --help).
python Analysis/07_peripheral/markers/feature_extraction.py
python Analysis/07_peripheral/markers/finalize_peripheral.py
