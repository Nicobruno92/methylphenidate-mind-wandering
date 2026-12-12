#!/usr/bin/env bash
# Run the pupil preprocessing pipeline locally using the eyetracking environment.
# Usage:
#   bash run_local.sh                                          # all subjects
#   bash run_local.sh --subject 09 --session b                 # one session
#   bash run_local.sh --subject 09 --session b --task sartvisual

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate eyetracking

echo "=== Pupil Preprocessing Pipeline ==="
echo "Working dir : $SCRIPT_DIR"
echo "Started at  : $(date)"
echo ""

python "$SCRIPT_DIR/pupil_preprocessing.py" "$@"

echo ""
echo "Finished at : $(date)"
