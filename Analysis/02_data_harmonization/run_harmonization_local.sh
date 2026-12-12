#!/bin/bash
# =============================================================================
# WANDERING MIND DATA HARMONIZATION - LOCAL/INTERACTIVE SCRIPT
# =============================================================================
# This script runs the data harmonization pipeline sequentially (no Slurm).
# It processes XDF files and converts them to BIDS-compliant format.
# useful for debugging or running on a local machine/interactive node.
# =============================================================================

# -----------------------------------------------------------------------------
# CONFIGURATION - Modify these arrays to match your data
# -----------------------------------------------------------------------------
# You can comment out subjects to run only a subset
subjects=(02 03 04 05 06 07 08 09 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43)
sessions=(a b)
tasks=(sartauditiva sartvisual)

# -----------------------------------------------------------------------------
# SETUP
# -----------------------------------------------------------------------------
# Get the directory where this script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_ROOT="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel 2>/dev/null)"
if [ -z "$PROJECT_ROOT" ]; then
    # Fallback if not in a git repo
    PROJECT_ROOT="$(dirname "$(dirname "$SCRIPT_DIR")")"
fi

mkdir -p "$SCRIPT_DIR/logs"

# Try to load proxy if on cluster
if command -v module >/dev/null 2>&1; then
    module load proxy || true
fi

echo "=========================================="
echo "WANDERING MIND DATA HARMONIZATION (LOCAL)"
echo "=========================================="
echo "Date: $(date)"
echo "Script Dir: $SCRIPT_DIR"
echo "Project Root: $PROJECT_ROOT"
echo "=========================================="

# Activate Python environment
# Try to find conda and activate 'eeg'
if [ -z "$CONDA_DEFAULT_ENV" ] || [ "$CONDA_DEFAULT_ENV" != "eeg" ]; then
    echo "Activating 'eeg' environment..."
    if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
        . "$HOME/miniconda3/etc/profile.d/conda.sh"
    elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
        . "$HOME/anaconda3/etc/profile.d/conda.sh"
    fi
    
    if command -v conda >/dev/null 2>&1; then
        conda activate eeg || echo "Warning: Could not activate 'eeg' env."
    else
        echo "Warning: Conda not found. Assuming environment is already set."
    fi
else
    echo "Environment '$CONDA_DEFAULT_ENV' already active."
fi

# Constrain threading to reduce memory pressure
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg
export MNE_MEMMAP_MIN_SIZE=1M
export MNE_LOGGING_LEVEL=WARNING
export KMP_AFFINITY=disabled
export ORT_DISABLE_THREAD_AFFINITY=1

# -----------------------------------------------------------------------------
# RUN HARMONIZATION LOOP
# -----------------------------------------------------------------------------
HARM_SCRIPT="$SCRIPT_DIR/data_harmonization.py"
CONFIG_PATH="$SCRIPT_DIR/config.yaml"

for subject in "${subjects[@]}"; do
    for session in "${sessions[@]}"; do
        for task in "${tasks[@]}"; do
            
            echo "----------------------------------------------------------------"
            echo "Processing: sub-$subject ses-$session task-$task"
            echo "----------------------------------------------------------------"
            
            # Run the python script directly (no srun)
            python "$HARM_SCRIPT" \
                --config "$CONFIG_PATH" \
                --subject "$subject" \
                --session "$session" \
                --task "$task"
            
            exit_code=$?
            
            if [ $exit_code -ne 0 ]; then
                echo "ERROR: Failed for sub-$subject ses-$session task-$task (Exit code: $exit_code)"
                # Optional: exit on first error or continue? 
                # Uncomment the next line to stop on error
                # exit $exit_code
            else
                echo "Success: sub-$subject ses-$session task-$task"
            fi
            
        done
    done
done

echo "=========================================="
echo "All requested subjects processed."
echo "Finished: $(date)"
echo "=========================================="
