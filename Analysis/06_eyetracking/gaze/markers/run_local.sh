#!/usr/bin/env bash
# =============================================================================
# Gaze Feature Extraction — Local Sequential Run
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="$(which python)"

echo "============================================================"
echo " Gaze Feature Extraction (Markers)"
echo " $(date)"
echo "============================================================"

"$PYTHON" "$SCRIPT_DIR/gaze_markers.py" "$@"

echo ""
echo "============================================================"
echo " Finished at $(date)"
echo "============================================================"
