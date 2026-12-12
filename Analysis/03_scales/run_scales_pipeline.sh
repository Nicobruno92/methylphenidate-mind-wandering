#!/usr/bin/env bash
# run_scales_pipeline.sh — Score all psychometric scales and rebuild metadata.
#
# Execution order
# ---------------
# 1. build_metadata.py        reads results/Tareas exp mind-wandering.xlsx
#                             → results/metadata.csv  (wide, one row/subject)
#                             ** belief source: treatment_A/B cols from Experimento sheet **
#
# 2. score_baseline_scales.py reads data/scales/escalas basales MW.csv
#                             → data/scales/escalas_basales_puntuadas.csv
#
# 3. score_pre_scales.py      reads data/scales/escalas pre MW.xlsx
#                             → data/scales/escalas_pre_puntuadas.csv
#
# 4. score_post_scales.py     reads data/scales/escalas Post MW.csv
#                             → data/scales/escalas_post_puntuadas.csv
#
# 5. merge_scales.py          merges all scored files + results/metadata.csv
#                             ** treatment source: data/data_collection/blinding.csv **
#                             → results/metadata.csv  (long, one row/subject×session)
#                             → data/scales/scales_per_session.csv
#
# 6. build_bids_companions.py reads results/metadata.csv
#                             → results/metadata.json
#                             → results/participants.tsv
#                             → results/participants.json
#
# Usage
# -----
#   cd /path/to/wandering-mind
#   bash Analysis/03_scales/run_scales_pipeline.sh
#
# Requirements
# ------------
#   conda environment: eeg  (pandas, openpyxl, gitpython)

set -euo pipefail

# Resolve project root as the directory containing this script's repo root.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)"

cd "$PROJECT_ROOT"

RUN="conda run -n eeg python"

echo "============================================================"
echo "Scales pipeline — project root: $PROJECT_ROOT"
echo "============================================================"

echo ""
echo "[1/6] build_metadata.py  (reads Tareas Excel → results/metadata.csv wide)"
$RUN Analysis/03_scales/build_metadata.py

echo ""
echo "[2/6] score_baseline_scales.py  (escalas basales)"
$RUN Analysis/03_scales/score_baseline_scales.py

echo ""
echo "[3/6] score_pre_scales.py  (escalas pre-sesión)"
$RUN Analysis/03_scales/score_pre_scales.py

echo ""
echo "[4/6] score_post_scales.py  (escalas post-sesión)"
$RUN Analysis/03_scales/score_post_scales.py

echo ""
echo "[5/6] merge_scales.py  (merge + treatment from blinding.csv → metadata long)"
$RUN Analysis/03_scales/merge_scales.py

echo ""
echo "[6/6] build_bids_companions.py  (metadata.json / participants.tsv/.json)"
$RUN Analysis/03_scales/build_bids_companions.py

echo ""
echo "============================================================"
echo "Done. Outputs:"
echo "  results/metadata.csv          (100 rows × 114 cols)"
echo "  results/metadata.json"
echo "  results/participants.tsv"
echo "  results/participants.json"
echo "  data/scales/scales_per_session.csv"
echo "  data/scales/escalas_basales_puntuadas.csv"
echo "  data/scales/escalas_pre_puntuadas.csv"
echo "  data/scales/escalas_post_puntuadas.csv"
echo "============================================================"
