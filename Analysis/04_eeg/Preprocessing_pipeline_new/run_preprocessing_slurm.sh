#!/bin/bash
# =============================================================================
# WANDERING MIND EEG PREPROCESSING - SLURM JOB ARRAY
# =============================================================================
# Processes harmonized BIDS data through the preprocessing pipeline.
# Subjects and sessions are auto-discovered from the harmonized data.
# =============================================================================

## SLURM directives
#SBATCH --job-name=WM_EEGPreproc
#SBATCH --output=logs/preproc_%A_%a.out
#SBATCH --error=logs/preproc_%A_%a.err
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --mem=32G
#SBATCH --chdir=<PATH_TO_REPO>/Analysis/04_eeg/Preprocessing_pipeline_new

# Array: subjects * sessions * tasks
# Adjust based on actual data: e.g., 42 subjects * 2 sessions * 2 tasks = 168
# Use --array=0-167 or adjust as needed after checking harmonized data
#SBATCH --array=0-167

# -----------------------------------------------------------------------------
# SETUP
# -----------------------------------------------------------------------------
mkdir -p logs

# Set threading environment variables early to prevent library conflicts
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export KMP_AFFINITY=disabled
export ORT_DISABLE_THREAD_AFFINITY=1
export ONNX_DISABLE_THREADPOOL_AFFINITY=1
export ORT_NUM_THREADS=1
export ONNXRUNTIME_NUM_THREADS=1
export MKL_THREADING_LAYER=sequential
export MKL_DYNAMIC=FALSE
export TORCH_NUM_THREADS=1

module load proxy

echo "=========================================="
echo "WANDERING MIND EEG PREPROCESSING"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Array Task ID: $SLURM_ARRAY_TASK_ID"
echo "Node: $(hostname)"
echo "Date: $(date)"
echo "=========================================="

# Use the eeg env's interpreter directly by absolute path, bypassing
# `conda activate` entirely. `conda activate` inherits and prepends to the
# PATH/CONDA_* variables of whatever environment sbatch propagates from the
# submitting shell, which on this cluster has been observed to leave a
# stale env's `python` ahead of `eeg`'s on PATH even after a nominally
# successful activation. An absolute interpreter path is immune to that.
PYTHON_BIN="$HOME/miniforge3/envs/eeg/bin/python"
if [ ! -x "$PYTHON_BIN" ]; then
    echo "FATAL: eeg env interpreter not found at $PYTHON_BIN"
    exit 1
fi

if ! "$PYTHON_BIN" -c "import mne_bids" >/dev/null 2>&1; then
    echo "FATAL: $PYTHON_BIN cannot import mne_bids"
    exit 1
fi

# Additional MNE and plotting configuration
export MPLBACKEND=Agg
export MNE_MEMMAP_MIN_SIZE=1M
export MNE_LOGGING_LEVEL=WARNING

# Disable ICLabel due to onnxruntime threading issues on this cluster
# MNE's pattern matching for EOG/muscle artifacts is still effective
export DISABLE_ICLABEL=1

# -----------------------------------------------------------------------------
# SUBJECT/SESSION/TASK MAPPING
# -----------------------------------------------------------------------------
# Define subjects, sessions, and tasks (matching harmonized data)
# Adjust these arrays based on your actual harmonized data structure
subjects=(01 02 03 04 05 06 07 08 09 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42)
# subjects=(41)
sessions=(a b)
tasks=('sartauditiva' 'sartvisual')

n_sessions=${#sessions[@]}
n_tasks=${#tasks[@]}
n_per_subject=$((n_sessions * n_tasks))

subject_idx=$((SLURM_ARRAY_TASK_ID / n_per_subject))
remainder=$((SLURM_ARRAY_TASK_ID % n_per_subject))
session_idx=$((remainder / n_tasks))
task_idx=$((remainder % n_tasks))

# Bounds checking
if (( subject_idx >= ${#subjects[@]} )); then
    echo "Subject index $subject_idx out of range. Exiting."
    exit 0
fi

subject=${subjects[$subject_idx]}
session=${sessions[$session_idx]}
task=${tasks[$task_idx]}

echo "Processing: sub-$subject ses-$session task-$task"

# -----------------------------------------------------------------------------
# RUN PREPROCESSING
# -----------------------------------------------------------------------------
SCRIPT_DIR="<PATH_TO_REPO>/Analysis/04_eeg/Preprocessing_pipeline_new"
CONFIG_FILE="$SCRIPT_DIR/config.yaml"
PREPROC_SCRIPT="$SCRIPT_DIR/preprocessing_pipeline.py"

echo "  Config: $CONFIG_FILE"
echo "  Script: $PREPROC_SCRIPT"

# Use srun to avoid CPU binding issues
srun --cpu-bind=none --ntasks=1 "$PYTHON_BIN" "$PREPROC_SCRIPT" \
    --config "$CONFIG_FILE" \
    --subject "$subject" \
    --session "$session" \
    --task "$task"

exit_code=$?

echo "=========================================="
echo "Preprocessing completed with exit code: $exit_code"
echo "Finished: $(date)"
echo "=========================================="

exit $exit_code





