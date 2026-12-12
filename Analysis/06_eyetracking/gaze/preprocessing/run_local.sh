#!/usr/bin/env bash
# =============================================================================
# Gaze Preprocessing — Local Sequential Run
# =============================================================================
# Processes all subjects sequentially using the eyetracking conda environment.
#
# Usage:
#   bash run_local.sh                         # all subjects
#   bash run_local.sh --subject 06            # one subject (all sessions/tasks)
#   bash run_local.sh --subject 06 --session a --task sartvisual
#
# The script forwards all arguments to gaze_preprocessing.py.
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="python"

if [[ ! -x "$PYTHON" ]]; then
    echo "ERROR: Python not found at $PYTHON"
    echo "Activate the eyetracking conda environment or adjust the PYTHON variable."
    exit 1
fi

echo "============================================================"
echo " Gaze Preprocessing Pipeline"
echo " $(date)"
echo "============================================================"

"$PYTHON" "$SCRIPT_DIR/gaze_preprocessing.py" "$@"

echo ""
echo "============================================================"
echo " Finished at $(date)"
echo "============================================================"
