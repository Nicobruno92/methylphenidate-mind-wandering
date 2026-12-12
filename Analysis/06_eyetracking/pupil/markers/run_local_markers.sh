#!/usr/bin/env bash
# =============================================================================
# Pupil Markers — Local Sequential Run (Stage 2)
# =============================================================================
# Computes BPD, EPD, and blink metrics for all subjects.
# Subjects/tasks are auto-discovered from derivatives_root via config.yaml.
#
# Usage:
#   bash run_local_markers.sh                         # all subjects
#   bash run_local_markers.sh --subject 06            # one subject
#   bash run_local_markers.sh --subject 06 --session a --task sartvisual
#
# All arguments are forwarded to pupil_markers.py.
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "============================================================"
echo " Pupil Markers Pipeline (Stage 2)"
echo " $(date)"
echo "============================================================"

conda run -n eyetracking python "$SCRIPT_DIR/pupil_markers.py" "$@"

echo ""
echo "============================================================"
echo " Finished at $(date)"
echo "============================================================"
