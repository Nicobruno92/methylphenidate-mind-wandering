#!/bin/bash

# SLURM array runner for Junifer elements - Wandering Mind Project
# Discovers elements dynamically by scanning the derivatives directory.
# No elements CSV files needed - everything is generated in memory.
#
# Usage (sbatch):
#   CONFIG_TYPE=evoked sbatch --array=0-$(python discover_elements.py -d evoked -c)-1 slurm_array_junifer.sh
#
# Or let run_full_pipeline.sh handle it automatically.

#SBATCH --job-name=WM_markers
#SBATCH --output=logs/WM_markers_%A_%a.out
#SBATCH --error=logs/WM_markers_%A_%a.err
#SBATCH --cpus-per-task=4
#SBATCH --time=08:00:00
#SBATCH --mem=8G

set -euo pipefail

# Parameters (overridable)
CONFIG_TYPE=${CONFIG_TYPE:-state}  # "state", "evoked" or "sleep"
WORKDIR=${WORKDIR:-<PATH_TO_REPO>/Analysis/04_eeg/junifer_markers/1.markers_h5_creation}
CONDA_ENV=${CONDA_ENV:-junifer-eeg-2}
SHELL_KIND=${SHELL:-zsh}
CONFIG=${CONFIG:-${WORKDIR}/config_${CONFIG_TYPE}.yaml}
LOG_DIR=${LOG_DIR:-${WORKDIR}/logs}
PYTHONPATH_EXTRA=${PYTHONPATH_EXTRA:-}

mkdir -p "$LOG_DIR"

# Resolve the env's own bin directory directly and prepend it to PATH,
# bypassing `conda activate`. `conda activate` inherits/prepends onto
# whatever PATH sbatch propagated from the submitting shell, which on this
# cluster has been observed to leave a stale env's `python`/`junifer` ahead
# of the target env's on PATH even after a nominally successful activation
# (see Analysis/04_eeg/Preprocessing_pipeline_new/run_preprocessing_slurm.sh
# for the same issue and fix). Prepending the absolute bin dir is immune.
set +u
for CONDA_ROOT in "$HOME/miniforge3" "$HOME/miniconda3" "$HOME/anaconda3"; do
  if [ -d "$CONDA_ROOT/envs/$CONDA_ENV" ]; then
    export PATH="$CONDA_ROOT/envs/$CONDA_ENV/bin:$PATH"
    break
  fi
done
set -u

if ! command -v python >/dev/null 2>&1 || ! python -c "import junifer" >/dev/null 2>&1; then
  echo "[FATAL] Could not resolve a working '$CONDA_ENV' python with junifer on PATH"
  exit 1
fi

# Constrain threading to reduce cluster contention
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export VECLIB_MAXIMUM_THREADS=${VECLIB_MAXIMUM_THREADS:-1}
export NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-1}
export MPLBACKEND=${MPLBACKEND:-Agg}
export MNE_MEMMAP_MIN_SIZE=${MNE_MEMMAP_MIN_SIZE:-1M}
export MNE_LOGGING_LEVEL=${MNE_LOGGING_LEVEL:-WARNING}
export KMP_AFFINITY=${KMP_AFFINITY:-disabled}
export ORT_DISABLE_THREAD_AFFINITY=${ORT_DISABLE_THREAD_AFFINITY:-1}
set -u

# junifer_eeg / reader_picnic / sart_datagrabber_picnic are installed editable
# in the junifer-eeg-2 env, so no PYTHONPATH override is needed by default.
if [ -n "${PYTHONPATH_EXTRA}" ]; then
  export PYTHONPATH="${PYTHONPATH_EXTRA}:${PYTHONPATH:-}"
fi

cd "$WORKDIR"

# Get task ID
TASK_ID=${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID not set}

# Discover element dynamically using Python script
ELEMENT=$(python discover_elements.py --desc "${CONFIG_TYPE}" --index "${TASK_ID}")

if [ -z "$ELEMENT" ]; then
  echo "[ERROR] No element found for index $TASK_ID and CONFIG_TYPE=${CONFIG_TYPE}"
  exit 1
fi

# Parse comma-separated subject,session,task,desc for logging
SUBJECT=$(echo "$ELEMENT" | awk -F, '{print $1}')
SESSION=$(echo "$ELEMENT" | awk -F, '{print $2}')
TASK=$(echo "$ELEMENT" | awk -F, '{print $3}')
DESC=$(echo "$ELEMENT" | awk -F, '{print $4}')

echo "[INFO] Job ${SLURM_ARRAY_JOB_ID:-NA}_${SLURM_ARRAY_TASK_ID:-NA} [${CONFIG_TYPE}] -> element: $SUBJECT,$SESSION,$TASK,$DESC"

# Extract storage URI from config to determine output directory
OUTPUT_URI=$(grep "uri:" "$CONFIG" | head -n 1 | awk '{print $2}')
OUTPUT_DIR=$(dirname "$OUTPUT_URI")
# Construct expected output filename (standard Junifer pattern for single_output=false)
OUTPUT_FILE="${OUTPUT_DIR}/element_${SUBJECT}_${SESSION}_${TASK}_${DESC}_markers.h5"

# Clean up existing file to force Junifer to write a new one
if [ -f "$OUTPUT_FILE" ]; then
  echo "[INFO] Removing existing marker file: $OUTPUT_FILE"
  rm -f "$OUTPUT_FILE"
fi

# Run the specific element
set -x
junifer run "$CONFIG" --verbose info --element "$ELEMENT"
set +x

echo "[INFO] Done [${CONFIG_TYPE}]: $SUBJECT,$SESSION,$TASK,$DESC"
